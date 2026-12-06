/*
 *   binary neurons network
 *   created by Ilya Shishkin
 *   cortl@yandex.ru
 *   https://github.com/cortl0/binary_neurons_network
 *   Licensed under the GNU Affero General Public License v3.0 or later
 */

#ifndef BNN_NEURONS_BINARY_H
#define BNN_NEURONS_BINARY_H

#include "neuron.h"

struct bnn_binary
{
    struct input_neuron
    {
        u_word address;
        u_word life_counter;
        bool memory;
    };

    bnn_neuron neuron_;
    input_neuron first;
    input_neuron second;
    bool in_work{false};
};

#endif // BNN_NEURONS_BINARY_H
