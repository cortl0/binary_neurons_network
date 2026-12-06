/*
 *   binary neurons network
 *   created by Ilya Shishkin
 *   cortl@yandex.ru
 *   https://github.com/cortl0/binary_neurons_network
 *   Licensed under the GNU Affero General Public License v3.0 or later
 */

#ifndef BNN_NEURONS_SENSOR_H
#define BNN_NEURONS_SENSOR_H

#include "neuron.h"

struct bnn_sensor
{
    bnn_neuron neuron_;
    u_word world_input_address{~u_word{0}};
};

#endif // BNN_NEURONS_SENSOR_H
