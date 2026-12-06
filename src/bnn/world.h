/*
 *   Binary Neurons Network
 *   created by Ilya Shishkin
 *   cortl@yandex.ru
 *   https://github.com/cortl0/binary_neurons_network
 *   Licensed under the GNU Affero General Public License v3.0 or later
 */

#ifndef BNN_WORLD_H
#define BNN_WORLD_H

#include "config.h"

struct bnn_world
{
    bool* data{nullptr};
    u_word size{0};
};

#endif // BNN_WORLD_H
