//! A fully connected neural network written from scratch in Rust, to learn how
//! one actually works. It follows 3Blue1Brown's neural network videos
//! (<https://www.3blue1brown.com/topics/neural-networks>) and chapters 1 and 2
//! of Michael Nielsen's "Neural Networks and Deep Learning"
//! (<http://neuralnetworksanddeeplearning.com>).
//!
//! The only dependency is `rand`, for the starting weights and for shuffling.
//!
//! ```
//! use neuralnet3b1b::NeuralNetwork;
//! use rand::{SeedableRng, rngs::StdRng};
//!
//! let mut rng = StdRng::seed_from_u64(1);
//! let network = NeuralNetwork::new(&[784, 16, 16, 10], &mut rng);
//! let output = network.feed_forward(&[0.0; 784]);
//! assert_eq!(output.len(), 10);
//! ```

pub mod mnist;

use rand::seq::SliceRandom;
use rand::{Rng, RngExt};

/// One example: the values for the input layer, and the output we want back.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub input: Vec<f64>,
    pub target: Vec<f64>,
}

/// A fully connected feed-forward network of sigmoid neurons.
#[derive(Clone, Debug)]
pub struct NeuralNetwork {
    /// Neurons per layer, input layer first, such as `[784, 16, 16, 10]`.
    pub sizes: Vec<usize>,
    /// `weights[l][j][k]` connects neuron `k` in layer `l` to neuron `j` in
    /// layer `l + 1`. Each row holds one neuron's incoming weights, so
    /// `z = W·a + b` is one dot product per row.
    pub weights: Vec<Vec<Vec<f64>>>,
    /// `biases[l][j]` belongs to neuron `j` in layer `l + 1`. The input layer
    /// has no biases.
    pub biases: Vec<Vec<f64>>,
}

/// Everything the forward pass computed for one example, kept for backprop.
#[derive(Clone, Debug)]
pub struct ForwardPass {
    /// `zs[l]` holds the weighted inputs `z = W·a + b` of layer `l + 1`.
    pub zs: Vec<Vec<f64>>,
    /// `activations[l]` holds the outputs of layer `l`. `activations[0]` is
    /// the input.
    pub activations: Vec<Vec<f64>>,
}

/// How much the cost changes with each weight and bias, shaped like the
/// network's own weights and biases.
#[derive(Clone, Debug)]
pub struct Gradients {
    pub weights: Vec<Vec<Vec<f64>>>,
    pub biases: Vec<Vec<f64>>,
}

/// How well the network does on a set of samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evaluation {
    /// Samples whose strongest output neuron matches the target's.
    pub correct: usize,
    pub total: usize,
    /// The cost averaged over the samples.
    pub average_cost: f64,
}

impl Evaluation {
    pub fn accuracy(&self) -> f64 {
        self.correct as f64 / self.total as f64
    }
}

impl NeuralNetwork {
    /// Builds a network with the given layer sizes, input layer first.
    ///
    /// Weights start at random in ±√(6 / (inputs + outputs)), which is
    /// Xavier (Glorot) initialization. Starting them between 0 and 1 doesn't
    /// work with 784 inputs: every weighted sum in the first hidden layer
    /// comes out large and positive, far out where the sigmoid is flat, so
    /// its slope and every gradient through it are close to zero. Biases
    /// start at 0, because the random weights already make the neurons
    /// different from each other.
    pub fn new(sizes: &[usize], rng: &mut impl Rng) -> Self {
        assert!(
            sizes.len() >= 2,
            "a network needs at least an input and an output layer"
        );
        let weights = sizes
            .windows(2)
            .map(|pair| {
                let (inputs, outputs) = (pair[0], pair[1]);
                let limit = (6.0 / (inputs + outputs) as f64).sqrt();
                (0..outputs)
                    .map(|_| {
                        (0..inputs)
                            .map(|_| rng.random_range(-limit..=limit))
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let biases = sizes[1..].iter().map(|&size| vec![0.0; size]).collect();

        NeuralNetwork {
            sizes: sizes.to_vec(),
            weights,
            biases,
        }
    }

    /// How many weights and biases the network learns.
    pub fn parameter_count(&self) -> usize {
        self.sizes
            .windows(2)
            .map(|pair| (pair[0] + 1) * pair[1])
            .sum()
    }

    /// Runs `input` through every layer and returns the output layer.
    pub fn feed_forward(&self, input: &[f64]) -> Vec<f64> {
        self.weights.iter().zip(&self.biases).fold(
            input.to_vec(),
            |activation, (weights, biases)| {
                weighted_sum(weights, &activation, biases)
                    .into_iter()
                    .map(sigmoid)
                    .collect()
            },
        )
    }

    /// The index of the output neuron that fires the most, which for MNIST
    /// is the digit the network thinks it sees.
    pub fn predict(&self, input: &[f64]) -> usize {
        argmax(&self.feed_forward(input))
    }

    /// Like [`feed_forward`](Self::feed_forward), but keeps every layer's
    /// weighted inputs and activations, which backprop needs.
    pub fn forward_pass(&self, input: &[f64]) -> ForwardPass {
        let mut zs = Vec::with_capacity(self.weights.len());
        let mut activations = Vec::with_capacity(self.sizes.len());
        activations.push(input.to_vec());

        for (weights, biases) in self.weights.iter().zip(&self.biases) {
            let z = weighted_sum(weights, activations.last().unwrap(), biases);
            activations.push(z.iter().map(|&z| sigmoid(z)).collect());
            zs.push(z);
        }
        ForwardPass { zs, activations }
    }

    /// Backpropagation for one example: adds the gradient of its cost to
    /// `gradients`.
    ///
    /// The cost is 3Blue1Brown's `C₀ = Σⱼ (aᴸⱼ - yⱼ)²`. Writing `δˡ` for
    /// `∂C₀/∂zˡ`, how much the cost changes with each weighted input of layer
    /// `l`, the four equations from chapter 2 of Nielsen's book are:
    ///
    /// - BP1, output layer: `δᴸ = 2(aᴸ - y) ⊙ σ′(zᴸ)`
    /// - BP2, one layer back: `δˡ = ((Wˡ⁺¹)ᵀ δˡ⁺¹) ⊙ σ′(zˡ)`
    /// - BP3, each bias: `∂C₀/∂bˡⱼ = δˡⱼ`
    /// - BP4, each weight: `∂C₀/∂wˡⱼₖ = aˡ⁻¹ₖ δˡⱼ`
    ///
    /// It adds rather than overwrites, so a mini-batch can sum all of its
    /// examples into one set of gradients.
    pub fn backprop(&self, sample: &Sample, gradients: &mut Gradients) {
        let ForwardPass { zs, activations } = self.forward_pass(&sample.input);

        // BP1: the error at the output layer.
        let output = activations.last().unwrap();
        let delta: Vec<f64> = output
            .iter()
            .zip(&sample.target)
            .zip(zs.last().unwrap())
            .map(|((a, y), &z)| 2.0 * (a - y) * sigmoid_derivative(z))
            .collect();

        // TODO(bob): BP2, BP3 and BP4. Walk back from the last set of
        // weights to the first, adding into `gradients.weights[l]` and
        // `gradients.biases[l]`. `delta` starts as the error of the output
        // layer, the one `self.weights[self.weights.len() - 1]` feeds.
        // `transpose` and `dot` below help with BP2. `cargo test backprop`
        // checks your answer by nudging every weight and bias.
        let _ = (delta, gradients, transpose);
        todo!("backprop: BP2, BP3 and BP4")
    }

    /// One epoch of stochastic gradient descent: shuffle the training data,
    /// split it into mini-batches, and take one gradient descent step per
    /// mini-batch.
    pub fn train_epoch(
        &mut self,
        training_data: &mut [Sample],
        batch_size: usize,
        learning_rate: f64,
        rng: &mut impl Rng,
    ) {
        assert!(batch_size > 0, "batch size must be at least 1");
        training_data.shuffle(rng);
        let mut gradients = Gradients::zeros(&self.sizes);
        for batch in training_data.chunks(batch_size) {
            self.update_mini_batch(batch, learning_rate, &mut gradients);
        }
    }

    /// One gradient descent step using the average gradient over `batch`.
    ///
    /// Backprop runs once for every example, and the step uses the average of
    /// their gradients. Averaging the examples' costs first and running
    /// backprop once would not give the same answer, because each example's
    /// gradient depends on its own activations.
    fn update_mini_batch(
        &mut self,
        batch: &[Sample],
        learning_rate: f64,
        gradients: &mut Gradients,
    ) {
        gradients.clear();
        for sample in batch {
            self.backprop(sample, gradients);
        }

        let step = learning_rate / batch.len() as f64;
        let weights = self.weights.iter_mut().flatten().flatten();
        for (weight, gradient) in weights.zip(gradients.weights.iter().flatten().flatten()) {
            *weight -= step * gradient;
        }
        let biases = self.biases.iter_mut().flatten();
        for (bias, gradient) in biases.zip(gradients.biases.iter().flatten()) {
            *bias -= step * gradient;
        }
    }

    /// Counts how many samples the network gets right, and their average
    /// cost.
    pub fn evaluate(&self, data: &[Sample]) -> Evaluation {
        let mut correct = 0;
        let mut total_cost = 0.0;
        for sample in data {
            let output = self.feed_forward(&sample.input);
            if argmax(&output) == argmax(&sample.target) {
                correct += 1;
            }
            total_cost += cost(&output, &sample.target);
        }
        Evaluation {
            correct,
            total: data.len(),
            average_cost: total_cost / data.len() as f64,
        }
    }
}

impl Gradients {
    /// All-zero gradients for a network with these layer sizes.
    pub fn zeros(sizes: &[usize]) -> Self {
        Gradients {
            weights: sizes
                .windows(2)
                .map(|pair| vec![vec![0.0; pair[0]]; pair[1]])
                .collect(),
            biases: sizes[1..].iter().map(|&size| vec![0.0; size]).collect(),
        }
    }

    fn clear(&mut self) {
        self.weights
            .iter_mut()
            .flatten()
            .flatten()
            .for_each(|g| *g = 0.0);
        self.biases.iter_mut().flatten().for_each(|g| *g = 0.0);
    }
}

/// The index of the largest value.
pub fn argmax(values: &[f64]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(index, _)| index)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `W·a + b` for one layer: each neuron's weighted sum of the previous
/// layer's activations plus its bias. These are the `z` values, before the
/// sigmoid.
fn weighted_sum(weights: &[Vec<f64>], layer: &[f64], biases: &[f64]) -> Vec<f64> {
    weights
        .iter()
        .zip(biases)
        .map(|(row, bias)| dot(row, layer) + bias)
        .collect()
}

/// σ(z) = 1 / (1 + e^(-z)) squashes any number into the range 0 to 1.
fn sigmoid(z: f64) -> f64 {
    // https://calculus.subwiki.org/wiki/Logistic_function
    1.0 / (1.0 + (-z).exp())
}

/// σ′(z) = σ(z)(1 - σ(z)), the slope of the sigmoid at z.
fn sigmoid_derivative(z: f64) -> f64 {
    let s = sigmoid(z);
    s * (1.0 - s)
}

/// 3Blue1Brown's cost for one example: the sum of the squared differences
/// between what the network output and what we wanted.
fn cost(actual: &[f64], expected: &[f64]) -> f64 {
    actual
        .iter()
        .zip(expected)
        .map(|(a, y)| (a - y).powi(2))
        .sum()
}

// https://gudok.xyz/transpose/
fn transpose(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    // from https://stackoverflow.com/questions/64498617/how-to-transpose-a-vector-of-vectors-in-rust
    let len = matrix[0].len();
    let mut rows: Vec<_> = matrix.iter().map(|row| row.iter()).collect();
    (0..len)
        .map(|_| {
            rows.iter_mut()
                .map(|row| *row.next().unwrap())
                .collect::<Vec<f64>>()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn test_weighted_sum() {
        let weights = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
        ];
        let input_layer = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let bias = vec![1.0, 2.0, 4.0];
        let expected = vec![55.0 + 1.0, 55.0 + 2.0, 55.0 + 4.0];
        assert_eq!(weighted_sum(&weights, &input_layer, &bias), expected);
    }

    #[test]
    fn test_sigmoid() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(sigmoid(1.0), 1.0 / (1.0 + (-1.0f64).exp()));
        assert!(sigmoid(10.0) > 0.9999);
        assert!(sigmoid(-10.0) < 0.0001);
        assert!((sigmoid(-2.0) - (1.0 - sigmoid(2.0))).abs() < 1e-12);
    }

    #[test]
    fn test_sigmoid_derivative_matches_slope() {
        let h = 1e-6;
        for z in [-3.0, -0.5, 0.0, 0.7, 4.0] {
            let slope = (sigmoid(z + h) - sigmoid(z - h)) / (2.0 * h);
            assert!((sigmoid_derivative(z) - slope).abs() < 1e-9);
        }
    }

    #[test]
    fn test_transpose() {
        let t0: Vec<Vec<f64>> = vec![vec![0.0, 1.0, 2.0], vec![3.0, 4.0, 5.0]];
        assert_eq!(
            transpose(&t0),
            vec![vec![0.0, 3.0], vec![1.0, 4.0], vec![2.0, 5.0]]
        );
    }

    #[test]
    fn test_argmax() {
        assert_eq!(argmax(&[0.1, 0.7, 0.2]), 1);
        assert_eq!(argmax(&[0.0, 0.0, 0.0, 1.0]), 3);
    }

    #[test]
    fn new_network_has_the_right_shapes() {
        let mut rng = StdRng::seed_from_u64(1);
        let network = NeuralNetwork::new(&[784, 16, 16, 10], &mut rng);

        let shapes: Vec<(usize, usize)> = network
            .weights
            .iter()
            .map(|w| (w.len(), w[0].len()))
            .collect();
        assert_eq!(shapes, vec![(16, 784), (16, 16), (10, 16)]);
        let bias_sizes: Vec<usize> = network.biases.iter().map(Vec::len).collect();
        assert_eq!(bias_sizes, vec![16, 16, 10]);
        assert_eq!(network.parameter_count(), 13_002);
        assert_eq!(network.feed_forward(&[0.5; 784]).len(), 10);
    }

    #[test]
    fn forward_pass_matches_feed_forward() {
        let mut rng = StdRng::seed_from_u64(2);
        let network = NeuralNetwork::new(&[5, 4, 3], &mut rng);
        let input = [0.1, 0.2, 0.3, 0.4, 0.5];

        let pass = network.forward_pass(&input);
        assert_eq!(pass.activations.len(), 3);
        assert_eq!(pass.zs.len(), 2);
        assert_eq!(pass.activations[0], input);
        assert_eq!(pass.activations[2], network.feed_forward(&input));
    }

    /// Checks backprop against the definition of a derivative: nudge each
    /// weight and bias up and down a tiny bit and measure how the cost moves.
    /// If backprop has a bug anywhere, this test catches it.
    #[test]
    fn backprop_matches_numerical_gradient() {
        let mut rng = StdRng::seed_from_u64(3);
        let mut network = NeuralNetwork::new(&[4, 5, 3, 2], &mut rng);
        // Non-zero biases, so their effect on the cost is tested too.
        for bias in network.biases.iter_mut().flatten() {
            *bias = rng.random_range(-1.0..1.0);
        }
        let sample = Sample {
            input: vec![0.1, 0.9, 0.4, 0.6],
            target: vec![1.0, 0.0],
        };

        let mut gradients = Gradients::zeros(&network.sizes);
        network.backprop(&sample, &mut gradients);

        let cost_of =
            |network: &NeuralNetwork| cost(&network.feed_forward(&sample.input), &sample.target);
        let h = 1e-6;
        let assert_close = |backprop: f64, numerical: f64, what: String| {
            assert!(
                (backprop - numerical).abs() < 1e-7,
                "{what}: backprop says {backprop}, nudging says {numerical}"
            );
        };

        for l in 0..network.weights.len() {
            for j in 0..network.weights[l].len() {
                for k in 0..network.weights[l][j].len() {
                    let original = network.weights[l][j][k];
                    network.weights[l][j][k] = original + h;
                    let up = cost_of(&network);
                    network.weights[l][j][k] = original - h;
                    let down = cost_of(&network);
                    network.weights[l][j][k] = original;
                    let numerical = (up - down) / (2.0 * h);
                    assert_close(
                        gradients.weights[l][j][k],
                        numerical,
                        format!("weights[{l}][{j}][{k}]"),
                    );
                }

                let original = network.biases[l][j];
                network.biases[l][j] = original + h;
                let up = cost_of(&network);
                network.biases[l][j] = original - h;
                let down = cost_of(&network);
                network.biases[l][j] = original;
                let numerical = (up - down) / (2.0 * h);
                assert_close(
                    gradients.biases[l][j],
                    numerical,
                    format!("biases[{l}][{j}]"),
                );
            }
        }
    }

    #[test]
    fn mini_batch_step_lowers_the_cost() {
        let mut rng = StdRng::seed_from_u64(4);
        let mut network = NeuralNetwork::new(&[3, 4, 2], &mut rng);
        let batch = vec![
            Sample {
                input: vec![0.0, 0.5, 1.0],
                target: vec![1.0, 0.0],
            },
            Sample {
                input: vec![1.0, 0.5, 0.0],
                target: vec![0.0, 1.0],
            },
        ];
        let before = network.evaluate(&batch).average_cost;
        let mut gradients = Gradients::zeros(&network.sizes);
        network.update_mini_batch(&batch, 0.5, &mut gradients);
        let after = network.evaluate(&batch).average_cost;
        assert!(after < before, "cost went from {before} to {after}");
    }

    /// XOR can't be solved by a single neuron, so this needs the hidden
    /// layer, backprop and mini-batch training all working together.
    #[test]
    fn learns_xor() {
        let mut rng = StdRng::seed_from_u64(5);
        let mut network = NeuralNetwork::new(&[2, 4, 1], &mut rng);
        let mut data: Vec<Sample> = [
            ([0.0, 0.0], 0.0),
            ([0.0, 1.0], 1.0),
            ([1.0, 0.0], 1.0),
            ([1.0, 1.0], 0.0),
        ]
        .iter()
        .map(|(input, target)| Sample {
            input: input.to_vec(),
            target: vec![*target],
        })
        .collect();

        for _ in 0..3000 {
            network.train_epoch(&mut data, 2, 2.0, &mut rng);
        }
        for sample in &data {
            let output = network.feed_forward(&sample.input)[0];
            assert!(
                (output - sample.target[0]).abs() < 0.1,
                "XOR {:?} gave {output}, wanted {}",
                sample.input,
                sample.target[0]
            );
        }
    }
}
