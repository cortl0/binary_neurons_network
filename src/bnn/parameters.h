// Copyright (C) 2019 Ilya Shishkin cortl@yandex.ru
// https://github.com/cortl0/binary_neurons_network
// Licensed under the GNU Affero General Public License v3.0 or later
// See LICENSE file in the project root for full license information

#ifndef BNN_PARAMETERS_H
#define BNN_PARAMETERS_H

#include "random.h"
#include "state.h"

struct bnn_parameters
{
    u_word iteration{0};
    u_word quantity_of_initialized_neurons_binary{0};
    u_word candidate_for_kill{~u_word{0}};
    u_word size{0};
    bnn_random random_;
    bnn_state state{bnn_state::stopped};
    bool training{false};
    bnn_error_codes bnn_error_code{bnn_error_codes::ok};
};

#endif // BNN_PARAMETERS_H
