/*
 *   Binary Neurons Network
 *   created by Ilya Shishkin
 *   cortl@yandex.ru
 *   https://github.com/cortl0/binary_neurons_network
 *   Licensed under the GNU Affero General Public License v3.0 or later
 */

#ifndef BNN_GPU_CUDA_MEMORY_H
#define BNN_GPU_CUDA_MEMORY_H

namespace bnn::gpu
{

struct memory
{
    int* host_data{nullptr};
    int* device_data{nullptr};
    int size{0};
    int offset;
};

} // namespace bnn::gpu::cuda

#endif // BNN_GPU_CUDA_MEMORY_H
