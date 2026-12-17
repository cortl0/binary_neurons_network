// Copyright (C) 2019 Ilya Shishkin cortl@yandex.ru
// https://github.com/cortl0/binary_neurons_network
// Licensed under the GNU Affero General Public License v3.0 or later
// See LICENSE file in the project root for full license information

#ifndef BNN_THREAD_H
#define BNN_THREAD_H

#include "random.h"

struct bnn_thread
{
    //u_word big_iteration{0};
    u_word iteration{0};
    u_word quantity_of_initialized_neurons_binary{0};
    bnn_random random_;
    u_word start_neuron{0};
    u_word length_in_us_in_power_of_two{0};
    u_word thread_number{0};
    u_word max_io_index{0};
    bool in_work{false};

#ifdef DEBUG
    debug debug_;
#endif
};

struct bnn_threads
{
    bnn_thread* data{nullptr};
    u_word size{0};
    u_word size_in_power_of_two{0};
    u_word neurons_per_thread{0};
    bnn_error_codes bnn_error_code{bnn_error_codes::ok};
};

#endif // BNN_THREAD_H
