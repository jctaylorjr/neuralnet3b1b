//! Reads the MNIST handwritten digits from the original IDX files: 60,000
//! training images and 10,000 test images, each 28 × 28 grayscale pixels with
//! a label from 0 to 9. `scripts/download-mnist.sh` downloads them.
//!
//! An IDX file is a small header of big-endian `u32`s followed by raw bytes:
//!
//! - images: magic number 2051, image count, rows, columns, then one byte
//!   per pixel (0 is white, 255 is black), row by row
//! - labels: magic number 2049, label count, then one byte per label

use std::fs;
use std::io;
use std::path::Path;

use crate::Sample;

/// Pixels along each side of an image.
pub const SIDE: usize = 28;
/// Pixels per image, and so the size of the network's input layer.
pub const PIXELS: usize = SIDE * SIDE;
/// One output neuron per digit.
pub const DIGITS: usize = 10;

const IMAGES_MAGIC: u32 = 2051;
const LABELS_MAGIC: u32 = 2049;

/// The training and test sets.
pub struct Mnist {
    pub training: Vec<Sample>,
    pub test: Vec<Sample>,
}

/// Loads both sets from `dir`, which holds the four unzipped IDX files.
pub fn load(dir: &Path) -> io::Result<Mnist> {
    Ok(Mnist {
        training: load_set(dir, "train")?,
        test: load_set(dir, "t10k")?,
    })
}

fn load_set(dir: &Path, prefix: &str) -> io::Result<Vec<Sample>> {
    let read = |name: String| {
        let path = dir.join(name);
        fs::read(&path).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))
    };
    let images = read(format!("{prefix}-images-idx3-ubyte"))?;
    let labels = read(format!("{prefix}-labels-idx1-ubyte"))?;
    parse(&images, &labels)
}

/// Pairs each image with its label. Pixels become inputs from 0.0 to 1.0,
/// and each label becomes a target with a 1.0 for its digit and 0.0
/// everywhere else.
pub fn parse(image_file: &[u8], label_file: &[u8]) -> io::Result<Vec<Sample>> {
    let images = parse_images(image_file)?;
    let labels = parse_labels(label_file)?;
    if images.len() != labels.len() {
        return Err(invalid(format!(
            "{} images but {} labels",
            images.len(),
            labels.len()
        )));
    }

    Ok(images
        .iter()
        .zip(labels)
        .map(|(pixels, &label)| Sample {
            input: pixels.iter().map(|&p| f64::from(p) / 255.0).collect(),
            target: one_hot(label),
        })
        .collect())
}

fn parse_images(bytes: &[u8]) -> io::Result<&[[u8; PIXELS]]> {
    check_magic(bytes, IMAGES_MAGIC, "image")?;
    let count = header_value(bytes, 1)?;
    let (rows, columns) = (header_value(bytes, 2)?, header_value(bytes, 3)?);
    if (rows, columns) != (SIDE, SIDE) {
        return Err(invalid(format!(
            "images are {rows}×{columns}, expected {SIDE}×{SIDE}"
        )));
    }
    let pixels = &bytes[16..];
    if pixels.len() != count * PIXELS {
        return Err(invalid(format!(
            "image file should hold {count} images of {PIXELS} bytes, but has {} bytes after the header",
            pixels.len()
        )));
    }
    // The length check above means no bytes are left over.
    let (images, _) = pixels.as_chunks::<PIXELS>();
    Ok(images)
}

fn parse_labels(bytes: &[u8]) -> io::Result<&[u8]> {
    check_magic(bytes, LABELS_MAGIC, "label")?;
    let count = header_value(bytes, 1)?;
    let labels = &bytes[8..];
    if labels.len() != count {
        return Err(invalid(format!(
            "label file should hold {count} labels, but has {}",
            labels.len()
        )));
    }
    if let Some(bad) = labels.iter().find(|&&label| usize::from(label) >= DIGITS) {
        return Err(invalid(format!("label {bad} is not a digit")));
    }
    Ok(labels)
}

fn check_magic(bytes: &[u8], expected: u32, kind: &str) -> io::Result<()> {
    let magic = header_value(bytes, 0)?;
    if magic != expected as usize {
        return Err(invalid(format!(
            "not an MNIST {kind} file: magic number is {magic}, expected {expected}"
        )));
    }
    Ok(())
}

/// The `index`th big-endian `u32` of the header.
fn header_value(bytes: &[u8], index: usize) -> io::Result<usize> {
    let start = index * 4;
    let field = bytes
        .get(start..start + 4)
        .ok_or_else(|| invalid("file is too short for an IDX header".to_string()))?;
    Ok(u32::from_be_bytes(field.try_into().unwrap()) as usize)
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// A target with 1.0 for `digit` and 0.0 for every other output neuron.
pub fn one_hot(digit: u8) -> Vec<f64> {
    let mut target = vec![0.0; DIGITS];
    target[usize::from(digit)] = 1.0;
    target
}

/// Draws an image as text, darker characters for darker pixels. Each pixel
/// is two characters wide so the digit isn't squashed, and blank rows above
/// and below the digit are left out.
pub fn render(pixels: &[f64]) -> String {
    const SHADES: [&str; 5] = ["  ", "░░", "▒▒", "▓▓", "██"];
    let shade = |p: f64| ((p * 4.0).round() as usize).min(4);
    let rows: Vec<&[f64]> = pixels.chunks(SIDE).collect();
    let blank = |row: &&[f64]| row.iter().all(|&p| shade(p) == 0);
    let first = rows.iter().position(|row| !blank(row)).unwrap_or(0);
    let last = rows.iter().rposition(|row| !blank(row)).unwrap_or(0);

    rows[first..=last]
        .iter()
        .map(|row| {
            let line: String = row.iter().map(|&p| SHADES[shade(p)]).collect();
            line.trim_end().to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image_file(magic: u32, count: u32, pixels: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for value in [magic, count, SIDE as u32, SIDE as u32] {
            bytes.extend_from_slice(&value.to_be_bytes());
        }
        bytes.extend_from_slice(pixels);
        bytes
    }

    fn label_file(labels: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&LABELS_MAGIC.to_be_bytes());
        bytes.extend_from_slice(&(labels.len() as u32).to_be_bytes());
        bytes.extend_from_slice(labels);
        bytes
    }

    #[test]
    fn parses_images_and_labels() {
        let mut pixels = vec![0u8; PIXELS];
        pixels.extend(vec![255u8; PIXELS]);
        let images = image_file(IMAGES_MAGIC, 2, &pixels);
        let labels = label_file(&[3, 7]);

        let samples = parse(&images, &labels).unwrap();
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].input, vec![0.0; PIXELS]);
        assert_eq!(samples[1].input, vec![1.0; PIXELS]);
        assert_eq!(samples[0].target, one_hot(3));
        assert_eq!(samples[1].target[7], 1.0);
        assert_eq!(samples[1].target.iter().sum::<f64>(), 1.0);
    }

    #[test]
    fn rejects_a_label_file_passed_as_images() {
        let labels = label_file(&[1]);
        let error = parse(&labels, &labels).unwrap_err();
        assert!(error.to_string().contains("magic number"), "{error}");
    }

    #[test]
    fn rejects_a_truncated_image_file() {
        let images = image_file(IMAGES_MAGIC, 2, &[0u8; PIXELS + 10]);
        let error = parse(&images, &label_file(&[1, 2])).unwrap_err();
        assert!(
            error.to_string().contains("should hold 2 images"),
            "{error}"
        );
    }

    #[test]
    fn rejects_mismatched_counts() {
        let images = image_file(IMAGES_MAGIC, 1, &[0u8; PIXELS]);
        let error = parse(&images, &label_file(&[1, 2])).unwrap_err();
        assert!(
            error.to_string().contains("1 images but 2 labels"),
            "{error}"
        );
    }

    #[test]
    fn rejects_an_empty_file() {
        let error = parse(&[], &[]).unwrap_err();
        assert!(error.to_string().contains("too short"), "{error}");
    }

    #[test]
    fn renders_dark_pixels_darker_and_crops_blank_rows() {
        let mut pixels = vec![0.0; PIXELS];
        // Row 5: one black pixel, then a gray one. Row 7: one light pixel.
        pixels[5 * SIDE] = 1.0;
        pixels[5 * SIDE + 1] = 0.5;
        pixels[7 * SIDE + 2] = 0.25;
        assert_eq!(render(&pixels), "██▒▒\n\n    ░░");
    }
}
