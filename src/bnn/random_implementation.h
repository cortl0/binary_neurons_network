// Copyright (C) 2019 Ilya Shishkin cortl@yandex.ru
// https://github.com/cortl0/binary_neurons_network
// Licensed under the GNU Affero General Public License v3.0 or later
// See LICENSE file in the project root for full license information

#ifndef BNN_RANDOM_IMPLEMENTATION_H
#define BNN_RANDOM_IMPLEMENTATION_H

#include "random.h"
#include "math.h"

auto bnn_random_splitmix64 = [BNN_LAMBDA_REFERENCE](uint64_t& x) -> uint64_t
{
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
};

auto bnn_random_rotl = [BNN_LAMBDA_REFERENCE](const uint64_t x, int k) -> uint64_t
{
    return (x << k) | (x >> (64 - k));
};

auto bnn_random_set = [BNN_LAMBDA_REFERENCE](
        bnn_random* random,
        uint64_t seed
        ) -> void
{
    random->s[0] = bnn_random_splitmix64(seed);
    random->s[1] = bnn_random_splitmix64(seed);
    random->s[2] = bnn_random_splitmix64(seed);
    random->s[3] = bnn_random_splitmix64(seed);
};

auto bnn_random_next = [BNN_LAMBDA_REFERENCE](
        bnn_random* random
        ) -> uint64_t
{
    const uint64_t result = bnn_random_rotl(random->s[1] * 5, 7) * 9;
    const uint64_t t = random->s[1] << 17;

    random->s[2] ^= random->s[0];
    random->s[3] ^= random->s[1];
    random->s[1] ^= random->s[2];
    random->s[0] ^= random->s[3];

    random->s[2] ^= t;
    random->s[3] = bnn_random_rotl(random->s[3], 45);

    return result;
};

auto bnn_random_push = [BNN_LAMBDA_REFERENCE](
        bnn_random* random,
        const bool i
        ) -> void
{
#ifdef DEBUG
    random->debug_.random_.sum_put += i * 2 - 1;
    ++random->debug_.random_.count_put;
#endif

    // TODO: Add protection against all-zero state (s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0),
    // which is an invalid absorbing state for Xoshiro256**.
    random->s[0] ^= (static_cast<uint64_t>(i) + 1) * 0x9e3779b97f4a7c15ULL;
    bnn_random_next(random);
};

auto bnn_random_pull = [BNN_LAMBDA_REFERENCE](
        bnn_random* random,
        u_word bits
        ) -> u_word
{
#ifdef DEBUG
    random->debug_.random_.count_get += bits;
#endif

    if(!bits)
        return 0;

    const uint64_t value = bnn_random_next(random);

    if(bits >= QUANTITY_OF_BITS_IN_WORD)
        return static_cast<u_word>(value);

    return static_cast<u_word>(value & ((1ULL << bits) - 1));
};

auto bnn_random_pull_under = [BNN_LAMBDA_REFERENCE](
        bnn_random* random,
        u_word to
        ) -> u_word
{
    u_word count = 0;

    while(to >>= 1)
        ++count;

    return bnn_random_pull(random, count);
};

#endif // BNN_RANDOM_IMPLEMENTATION_H
