# neuralnet3b1b

[![CI](https://github.com/jctaylorjr/neuralnet3b1b/actions/workflows/ci.yml/badge.svg)](https://github.com/jctaylorjr/neuralnet3b1b/actions/workflows/ci.yml)

A neural network written from scratch in Rust that learns to read handwritten
digits. No machine learning library is involved: the forward pass,
backpropagation and mini-batch gradient descent are all written by hand,
following [3Blue1Brown's neural network videos](https://www.3blue1brown.com/topics/neural-networks)
and chapters 1 and 2 of Michael Nielsen's
[*Neural Networks and Deep Learning*](http://neuralnetworksanddeeplearning.com).
The only dependency is `rand`, for the starting weights and for shuffling.

## Results

Trained on the 60,000 [MNIST](https://en.wikipedia.org/wiki/MNIST_database)
training images, and scored on the 10,000 test images it never trains on:

| Network | Weights and biases | Test accuracy after 30 epochs | Time per epoch |
| --- | ---: | ---: | ---: |
| 784-16-16-10, the network from 3Blue1Brown's videos | 13,002 | 94.7% | 0.8 s |
| 784-30-10 | 23,860 | 96.1% | 1.3 s |
| 784-100-10 | 79,510 | 97.9% | 4.4 s |

Every run used sigmoid neurons, 3Blue1Brown's squared-error cost, mini-batches
of 10, a learning rate of 0.5 and seed 1, on one core of a 2.3 GHz Intel Xeon.
Accuracy moves by a few tenths of a percent from one epoch to the next. Before
training, the network gets about 10% right, the same as guessing.

The `--show-mistakes` option draws test digits the network still gets wrong.
This one is from the 3Blue1Brown-sized network:

```
This is a 4, but the network read it as a 0:
                    ▓▓▓▓░░
                    ▒▒██▒▒                    ▒▒▒▒
                    ▒▒██▒▒                  ░░████
                    ▓▓██▒▒                  ▒▒██▓▓
                  ░░████▒▒                  ▓▓██░░
                  ▒▒████▒▒                  ▓▓██
                  ▓▓██▓▓                  ░░██▒▒
                ▒▒████░░                  ▓▓██▒▒
              ░░████▓▓                    ▓▓██▒▒
              ▓▓████░░                  ░░████░░
            ░░████▓▓                    ░░████░░
          ░░▓▓██▓▓                      ░░██▓▓
          ▒▒██████▒▒▒▒▒▒██████▓▓████░░  ▒▒██▒▒
          ████████████████████▓▓██▓▓██▓▓████░░
          ▒▒██████▓▓▓▓▓▓▒▒░░░░      ░░▓▓██▓▓
            ░░░░                      ▒▒██▒▒
                                        ░░
```

## Run it

You need [Rust](https://www.rust-lang.org/tools/install) 1.88 or newer.

```sh
git clone https://github.com/jctaylorjr/neuralnet3b1b
cd neuralnet3b1b
./scripts/download-mnist.sh     # about 11 MB, saved in data/
cargo run --release             # 784-16-16-10 for 30 epochs, under a minute
cargo run --release -- --hidden 100 --show-mistakes 3
cargo run --release -- --help   # every option
cargo test
```

The first run prints something like this:

```
Network 784-16-16-10 (13002 weights and biases), 60000 training and 10000 test images
Mini-batches of 10, learning rate 0.5, seed 1

Untrained: 974 / 10000 test images correct (9.74%), average cost 2.7552
Epoch  1: 9208 / 10000 test images correct (92.08%), average cost 0.1271, 0.7s
Epoch  2: 9255 / 10000 test images correct (92.55%), average cost 0.1161, 0.7s
Epoch  3: 9330 / 10000 test images correct (93.30%), average cost 0.1067, 0.8s
...
Epoch 30: 9470 / 10000 test images correct (94.70%), average cost 0.0843, 0.7s

Trained for 30 epochs in 25.3s
```

## How it works

Each layer is computed from the one before it: `z = W·a + b`, then
`a = σ(z)`, where σ is the sigmoid. The network is in [`src/lib.rs`](src/lib.rs):

- **`feed_forward`** runs an image's 784 pixels through the layers. The output
  layer has one neuron per digit, and the one that fires the most is the
  network's answer.
- **`backprop`** works out how much the cost of one example changes with every
  weight and bias, using the four equations from
  [chapter 2 of Nielsen's book](http://neuralnetworksanddeeplearning.com/chap2.html).
  δˡ is how much the cost changes with each `z` in layer l:

  | Equation | Meaning |
  | --- | --- |
  | BP1: δᴸ = 2(aᴸ − y) ⊙ σ′(zᴸ) | the error of the output layer |
  | BP2: δˡ = ((Wˡ⁺¹)ᵀ δˡ⁺¹) ⊙ σ′(zˡ) | carry the error back one layer |
  | BP3: ∂C/∂bˡⱼ = δˡⱼ | the gradient for each bias |
  | BP4: ∂C/∂wˡⱼₖ = aˡ⁻¹ₖ δˡⱼ | the gradient for each weight |

- **`train_epoch`** shuffles the training images and splits them into
  mini-batches of 10. For each mini-batch, `update_mini_batch` runs backprop on
  every image, averages their gradients, and moves every weight and bias one
  small step downhill. That makes 6,000 steps per pass over the data.
- [`src/mnist.rs`](src/mnist.rs) reads the original MNIST files, which are a
  short binary header followed by one byte per pixel, without a parsing
  library.

### Checking that backprop is right

A bug in backprop doesn't crash anything. The network just learns badly, which
is hard to notice. So the test `backprop_matches_numerical_gradient` checks it
against the definition of a derivative: in a small network, it nudges every
weight and bias up and down by 0.000001, measures how much the cost changes,
and checks that backprop got the same slope. Another test trains a network on
XOR, which a single neuron can't learn, so it needs the hidden layer, backprop
and training all working together.

## Bugs found along the way

The first version had a forward pass and half of backprop. Getting it to learn
meant fixing these:

- **The sigmoid had its sign flipped.** It computed `1 / (1 + e^z)`, which is
  σ(−z), so the gradients pointed the wrong way.
- **The weights were stored sideways.** Each weight matrix had one row per
  neuron of the *previous* layer, but the weighted sum takes one dot product
  per row, so the first hidden layer only ever saw the first 16 pixels.
- **The starting weights were between 0 and 1.** With 784 inputs, every
  weighted sum came out large and positive, far out where the sigmoid is flat.
  Its slope there is close to 0, so the gradients were too, and nothing
  learned. Weights now start small and centered on 0 (Xavier initialization).
- **Is it still batching if backprop runs on each example?** Yes. Mini-batch
  gradient descent runs backprop on every example and averages the gradients.
  Averaging the costs first and running backprop once doesn't work, because
  each example's gradient depends on its own activations.

## What's next

- A softmax output layer with a cross-entropy cost (Nielsen's chapter 3),
  which learns faster when the network is confidently wrong.
- Running each mini-batch on several CPU threads. `backprop` only reads the
  network, so the examples in a batch can run in parallel and add up their
  gradients at the end.
- A transformer, also from scratch.

## Notes and credits

- [`notes/`](notes) has screenshots from 3Blue1Brown's
  [Backpropagation calculus](https://www.3blue1brown.com/lessons/backpropagation-calculus)
  lesson, kept as study notes while working out backprop.
- MNIST is by Yann LeCun, Corinna Cortes and Christopher Burges.
- I wrote the first version of the network and the backprop step. Claude Code
  (an AI coding assistant) found the bugs above, reworked the network for
  mini-batch training, and wrote the MNIST reader, the tests, CI and a first
  draft of this README.
- Also from scratch in Rust: [SHA-256](https://github.com/jctaylorjr/mining).
