![Binary Neurons Network](img.png)

# Binary Neurons Network (BNN)

**Binary Neurons Network (BNN)** is an experimental architecture aimed at Artificial General Intelligence (AGI / Strong AI / HLAI) built from dynamic, asynchronous networks of two-input binary logic neurons.

Unlike conventional artificial neural networks based on floating-point matrix multiplications and offline backpropagation, BNN operates purely on binary signals (`0` and `1`) in continuous real time, rewiring its topology and adapting its behavior on the fly while interacting with an environment.

## Core Principles

### 1. AI Inside the Environment

* **Continuous Real-Time Operation:** There is no separation into "training mode" and "inference mode". The network lives inside an environment, receives binary sensory inputs, produces binary motor actions, and adapts continuously.
* **Purely Binary Signals:** Every neuron outputs only `0` or `1`. State transitions (`output_new != output_old`) carry information and drive structural plasticity.

### 2. Neuron Types

All neurons reside in a single flat memory arena and are evaluated asynchronously across parallel worker threads (CPU or CUDA):

* **Sensor Neurons (`bnn_sensor`):** Read binary states directly from the external environment (`input_`) and broadcast state changes into the network.
* **Binary Neurons (`bnn_binary`):** Hidden computational units with two inputs ($N_1, N_2$). When an uninitialized binary neuron binds to two active neurons that are currently changing their state, it memorizes their current outputs (`first.memory`, `second.memory`). This 2-bit memory selects one of four boolean logic functions ($f_1 \dots f_4$) from a fixed truth table (`calculation_table[2][2][2][2]`).
* **Motor Neurons (`bnn_motor`):** Drive external outputs (`output_`). Each motor maintains dynamic links to a set of binary neurons and tracks a signed `consensus` weight for each link:
  * Active connected neurons vote into the motor's `accumulator` according to the sign of their `consensus`.
  * When a connected neuron and the motor change state simultaneously, `consensus` is reinforced if they agree or weakened if they disagree.
  * On every step, the `accumulator` decays (`>>= 1`) and receives a small random exploration impulse (`±1`), preventing stagnation.

### 3. Dynamic Topology & Self-Organization

* **Asynchronous Evaluation:** Worker threads repeatedly pick random neurons within their partition and update them without global barrier locks.
* **Neurogenesis & Pruning:** Idle binary neurons continuously form new connections to active neurons. When the number of active binary neurons exceeds half of the available storage, randomly selected candidates are pruned (`life_counter` increments), automatically invalidating stale connections and freeing capacity for new pathways.

### 4. Pseudo-Random Number Generator (`Xoshiro256**`)

Randomness is a core structural driver in BNN—used for asynchronous neuron scheduling, wiring new connections, pruning, and motor exploration:
* **Per-Thread Lock-Free State:** Each worker thread (as well as the control thread) owns an independent 256-bit `Xoshiro256**` PRNG instance seeded via `SplitMix64`, eliminating shared-memory contention and cache invalidation.
* **Network Entropy Mixing:** Whenever any neuron changes its binary output (`output_new != output_old`), its state transition is XOR-mixed into the thread's PRNG state, coupling stochastic exploration directly to network activity.

### 5. Linearly Inseparable Tasks (XOR) & Why `NOT` is Unnecessary

* **Solving XOR Naturally:** Because each binary neuron captures input states at creation time and evaluates a two-input boolean function from $f_1 \dots f_4$ (including XOR/XNOR-equivalent mappings), a small multi-level group of binary neurons solves linearly inseparable problems such as `XOR` without gradient descent.
* **No Dedicated `NOT` Gate Required:** Logical negation is implicitly absorbed into the two-input truth table (`calculation_table`), making standalone single-input `NOT` neurons redundant.

## Usage Example

```cpp
#include <iostream>
#include <thread>

#include "common/architecture.h"

int main()
{
    constexpr bnn_settings bs
    {
        .quantity_of_neurons_in_power_of_two = 12, // 2^12 = 4096 neurons
        .input_length = 31,
        .output_length = 8,
        .motor_binaries_per_motor = 8,
        .quantity_of_threads_in_power_of_two = 1, // 2^1 = 2 threads
    };

    bnn::architecture bnn(bs);
    bnn.initialize();
    bnn.start();
    do {} while(bnn.get_state() != bnn_state::started);
    bool stop{false};

    auto manager_thread = std::thread([&stop]()
    {
        std::this_thread::sleep_for(std::chrono::seconds(2));
        stop = true;
        std::this_thread::sleep_for(std::chrono::seconds(1));
    });

    while(!stop)
    {
        static char input[bs.input_length + 1]{};
        static char output[bs.output_length + 1]{};
        static bool value;

        for (u_word i = 0; i < bs.input_length; i++)
        {
            value = rand() % 2;

            // Put data in BNN
            bnn.set_input(i, value);

            input[i] = value + 48;
        }

        for (u_word i = 0; i < bs.output_length; i++)
        {
            // Get data from BNN
            value = bnn.get_output(i);

            output[i] = value + 48;
        }

        std::cout << "input=" << input << " output=" << output << std::endl;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    bnn.stop();
    manager_thread.join();

    return 0;
}
```

## Build

The project uses **CMake** (C++17) and supports both CPU (`bnn-cpu`) and NVIDIA GPU (`bnn-cuda`) backends:

```bash
mkdir build && cd build
cmake ..
cmake --build .
```

## Example Projects

* **[./src/examples/minimal/](src/examples/minimal/)** - Minimal console example for CPU and CUDA backends.
* **[./src/examples/web/](src/examples/web/)** - *(Support suspended)* Qt WebEngine visual environment where BNN receives screen pixels as sensory input and controls gaze position and zoom via motor outputs.
* **[cortl0/device](https://github.com/cortl0/device)** - Practical hardware implementation of a physical device driven by Binary Neurons Network.
* **[cortl0/device_3d](https://github.com/cortl0/device_3d)** - Testing Binary Neurons Network inside a 3D simulated environment.

## Achievements

* **First Academic Mention:** Global Catastrophic Risk Institute (GCRI), *AGI-2020 Survey* ([055_agi-2020.pdf](http://gcrinstitute.org/papers/055_agi-2020.pdf), page 52).
* **GitHub Arctic Code Vault:** Preserved in the 2020 [GitHub Arctic Code Vault](https://github.com/cortl0?tab=achievements).

## Links & Community

* **Site:** [https://cortl0.github.io/binary_neurons_network](https://cortl0.github.io/binary_neurons_network)
* **Repository:** [https://github.com/cortl0/binary_neurons_network](https://github.com/cortl0/binary_neurons_network)
* **Telegram Channel:** [t.me/artificial_intelligence_bnn](https://t.me/artificial_intelligence_bnn)
* **Telegram Discussion Group:** [t.me/artificial_intelligence_bnn_grp](https://t.me/artificial_intelligence_bnn_grp)
* **Video Demonstration:** [YouTube](https://youtube.com/watch?v=z-TKgo2b8mg&t)
* **Forum Discussions:** [GotAI #1](http://gotai.net/forum/default.aspx?threadid=192413) | [GotAI #2](http://gotai.net/forum/default.aspx?threadid=276702) | [CyberForum](https://cyberforum.ru/ai/thread1834551.html)
* **AGI.place Notes:** [Entry #24](https://agi.place/?ai=9&id=24) | [Entry #26](https://agi.place/?ai=9&id=26) | [Entry #34](https://agi.place/?ai=9&id=34) | [Entry #48](https://agi.place/?ai=9&id=48)

## Author & Sponsorship

* **Author:** Ilya Shishkin (`cortl@yandex.ru`)
* **Status:** Open to research collaboration and project sponsorship.

## License

* **BNN (all files except `./index.html` and `./LICENSE-SITE`):**  
  Copyright (C) 2019-2027 Ilya Shishkin (`cortl@yandex.ru`)  
  Licensed under [GNU AGPL v3.0 or later](LICENSE).

* **Website (`./index.html`):**  
  Copyright (C) 2026-2027 Ilya Shishkin (`cortl@yandex.ru`)  
  Licensed under [MIT](LICENSE-SITE).
