// Keep the research pattern entry points in libsycl_infer.
//
// Their implementation lives in sycl_infer_core because the research plane
// (research/research_rpc.cpp) serves the same math from the worker process.
// A static archive only contributes the members a link actually needs, and
// nothing inside the shared library calls these - the external caller does -
// so without a reference here they would silently vanish from the C ABI.
// Taking their addresses is that reference; a renamed entry point stops
// compiling, which is exactly the alarm we want.
#include <sycl_infer/sycl_infer_research.h>

namespace {

struct pattern_exports {
    decltype(&syi_ffn_pattern_options_init) options_init;
    decltype(&syi_ffn_pattern_create) create;
    decltype(&syi_ffn_pattern_destroy) destroy;
    decltype(&syi_ffn_pattern_top) top;
    decltype(&syi_ffn_similarity_options_init) similarity_options_init;
    decltype(&syi_ffn_similarity) similarity;
};

// `used`: an unreferenced constant is otherwise fair game for the
// optimizer, and the relocations are the whole point.
__attribute__((used)) const pattern_exports kPatternExports = {
    &syi_ffn_pattern_options_init, &syi_ffn_pattern_create, &syi_ffn_pattern_destroy,
    &syi_ffn_pattern_top,          &syi_ffn_similarity_options_init, &syi_ffn_similarity,
};

} // namespace
