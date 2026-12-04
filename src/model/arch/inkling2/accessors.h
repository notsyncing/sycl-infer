#pragma once
#include <cassert>

#include "model.h"
#include "arch/inkling2/hparams.h"
#include "arch/inkling2/tensors.h"

namespace si {

inline inkling2_layer & inkling2_layer_of(layer_t & L) {
    assert(L.extras && L.extras->k == arch_layer::kind::inkling2);
    return static_cast<inkling2_layer &>(*L.extras);
}

inline const inkling2_layer & inkling2_layer_of(const layer_t & L) {
    assert(L.extras && L.extras->k == arch_layer::kind::inkling2);
    return static_cast<const inkling2_layer &>(*L.extras);
}

inline inkling2_model_extras & inkling2_extras(model & m) {
    assert(m.extras && m.extras->k == arch_model_extras::kind::inkling2);
    return static_cast<inkling2_model_extras &>(*m.extras);
}

inline const inkling2_model_extras & inkling2_extras(const model & m) {
    assert(m.extras && m.extras->k == arch_model_extras::kind::inkling2);
    return static_cast<const inkling2_model_extras &>(*m.extras);
}

} // namespace si
