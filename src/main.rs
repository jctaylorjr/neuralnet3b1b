use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Instant;

use neuralnet3b1b::{NeuralNetwork, argmax, mnist};
use rand::SeedableRng;
use rand::rngs::StdRng;

const USAGE: &str = "\
Trains a neural network to read handwritten digits (MNIST).

Usage: cargo run --release -- [options]

Options:
  --hidden <sizes>       hidden layer sizes, comma-separated  [default: 16,16]
  --epochs <n>           passes over the 60,000 training images  [default: 30]
  --batch-size <n>       images per gradient descent step  [default: 10]
  --learning-rate <x>    how big each step is  [default: 0.5]
  --seed <n>             seed for the starting weights and shuffling  [default: 1]
  --data <folder>        where the MNIST files are  [default: data]
  --show-mistakes <n>    afterwards, draw n test digits it got wrong  [default: 0]
  -h, --help             show this message

Download the data first with scripts/download-mnist.sh.";

struct Options {
    hidden: Vec<usize>,
    epochs: usize,
    batch_size: usize,
    learning_rate: f64,
    seed: u64,
    data: PathBuf,
    show_mistakes: usize,
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Option<Options>, String> {
    let mut options = Options {
        hidden: vec![16, 16],
        epochs: 30,
        batch_size: 10,
        learning_rate: 0.5,
        seed: 1,
        data: PathBuf::from("data"),
        show_mistakes: 0,
    };

    while let Some(flag) = args.next() {
        if flag == "-h" || flag == "--help" {
            return Ok(None);
        }
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--hidden" => {
                options.hidden = value
                    .split(',')
                    .map(|size| parse(&flag, size.trim()))
                    .collect::<Result<_, _>>()?;
            }
            "--epochs" => options.epochs = parse(&flag, &value)?,
            "--batch-size" => options.batch_size = parse(&flag, &value)?,
            "--learning-rate" => options.learning_rate = parse(&flag, &value)?,
            "--seed" => options.seed = parse(&flag, &value)?,
            "--data" => options.data = PathBuf::from(value),
            "--show-mistakes" => options.show_mistakes = parse(&flag, &value)?,
            _ => return Err(format!("unknown option {flag}")),
        }
    }

    if options.batch_size == 0 || options.hidden.contains(&0) {
        return Err("batch size and layer sizes must be at least 1".to_string());
    }
    Ok(Some(options))
}

fn parse<T: FromStr>(flag: &str, value: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("{value:?} is not a valid value for {flag}"))
}

/// "an 8", but "a 7".
fn article(digit: usize) -> &'static str {
    if digit == 8 { "an" } else { "a" }
}

fn plural(count: usize, noun: &str) -> String {
    if count == 1 {
        format!("1 {noun}")
    } else {
        format!("{count} {noun}s")
    }
}

fn main() -> ExitCode {
    let options = match parse_args(std::env::args().skip(1)) {
        Ok(Some(options)) => options,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(message) => {
            eprintln!("{message}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };

    let data = match mnist::load(&options.data) {
        Ok(data) => data,
        Err(error) => {
            eprintln!("Couldn't load MNIST: {error}\nRun scripts/download-mnist.sh first.");
            return ExitCode::FAILURE;
        }
    };
    let mut training = data.training;
    let test = data.test;

    let mut sizes = vec![mnist::PIXELS];
    sizes.extend(&options.hidden);
    sizes.push(mnist::DIGITS);

    let mut rng = StdRng::seed_from_u64(options.seed);
    let mut network = NeuralNetwork::new(&sizes, &mut rng);

    let layers: Vec<String> = sizes.iter().map(usize::to_string).collect();
    println!(
        "Network {} ({} weights and biases), {} training and {} test images",
        layers.join("-"),
        network.parameter_count(),
        training.len(),
        test.len()
    );
    println!(
        "Mini-batches of {}, learning rate {}, seed {}\n",
        options.batch_size, options.learning_rate, options.seed
    );

    let report = |label: String, network: &NeuralNetwork, seconds: Option<f64>| {
        let result = network.evaluate(&test);
        let time = seconds.map_or(String::new(), |s| format!(", {s:.1}s"));
        println!(
            "{label}: {} / {} test images correct ({:.2}%), average cost {:.4}{time}",
            result.correct,
            result.total,
            100.0 * result.accuracy(),
            result.average_cost
        );
    };

    report("Untrained".to_string(), &network, None);
    let start = Instant::now();
    for epoch in 1..=options.epochs {
        let epoch_start = Instant::now();
        network.train_epoch(
            &mut training,
            options.batch_size,
            options.learning_rate,
            &mut rng,
        );
        let seconds = epoch_start.elapsed().as_secs_f64();
        report(format!("Epoch {epoch:>2}"), &network, Some(seconds));
    }
    println!(
        "\nTrained for {} in {:.1}s",
        plural(options.epochs, "epoch"),
        start.elapsed().as_secs_f64()
    );

    let mistakes = test
        .iter()
        .map(|sample| (sample, network.predict(&sample.input)))
        .filter(|(sample, guess)| *guess != argmax(&sample.target))
        .take(options.show_mistakes);
    for (sample, guess) in mistakes {
        let digit = argmax(&sample.target);
        println!(
            "\nThis is {} {digit}, but the network read it as {} {guess}:\n{}",
            article(digit),
            article(guess),
            mnist::render(&sample.input)
        );
    }

    ExitCode::SUCCESS
}
