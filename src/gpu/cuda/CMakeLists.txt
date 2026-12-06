#
#   Binary Neurons Network
#   created by Ilya Shishkin
#   cortl@yandex.ru
#   https://github.com/cortl0/binary_neurons_network
#   Licensed under the GNU Affero General Public License v3.0 or later
#

cmake_minimum_required(VERSION 3.17)

project(bnn-cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(SOURCES
    cuda.cu
    ../../common/logger.cpp
    )

add_library(${PROJECT_NAME} STATIC ${SOURCES})
