// Copyright (C) 2019 Ilya Shishkin cortl@yandex.ru
// https://github.com/cortl0/binary_neurons_network
// Licensed under the GNU Affero General Public License v3.0 or later
// See LICENSE file in the project root for full license information

#ifndef BNN_BNN_H
#define BNN_BNN_H

#include "neurons/storage.h"
#include "parameters.h"
#include "thread.h"
#include "world.h"

struct bnn_bnn
{
    bnn_parameters parameters_;
    bnn_world input_;
    bnn_world output_;
    bnn_storage_array storage_;
    bnn_motor::binaries motor_binaries_;
    bnn_threads threads_;

#ifdef DEBUG
    debug debug_;
#endif
};

#endif // BNN_BNN_H
