// Copyright (C) 2019 Ilya Shishkin cortl@yandex.ru
// https://github.com/cortl0/binary_neurons_network
// Licensed under the GNU Affero General Public License v3.0 or later
// See LICENSE file in the project root for full license information

#ifndef BNN_RANDOM_H
#define BNN_RANDOM_H

#include <cstdint>

#include "config.h"

struct bnn_random
{
    uint64_t s[4]{0, 0, 0, 0};

#ifdef DEBUG
    debug debug_;
#endif
};

#endif // BNN_RANDOM_H
