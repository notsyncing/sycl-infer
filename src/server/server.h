#pragma once
#include <string>

#include "engine.h"

namespace si {

struct server_config {
    std::string model_id = "sycl-infer"; // fallback when the GGUF has no general.name
    // loopback by default; the API is unauthenticated, so a routable bind
    // address exposes the engine to anyone who can reach the port
    std::string host = "127.0.0.1";
    int port = 8080;
    int n_threads = 4;
    // The control plane (JSON-RPC over TCP): the router's channel for the
    // model's identity, its device memory and a graceful stop.  Disabled
    // unless a port is given, and loopback unless a host is given.
    std::string control_host = "127.0.0.1";
    int control_port = 0;
    // The control plane's shared secret: empty = the control plane is open
    // (which is fine on the loopback, and NOT fine anywhere else - it can
    // stop this worker and read its device report).
    std::string control_token;
    // The C API plane (JSON-RPC over TCP): everything the Python binding can
    // call (generation/chat, tokenize, info/stats, research probes) on this
    // worker's loaded model.  A separate listener, token and protocol from the
    // control plane, because it is a different job (the model's API, not
    // lifecycle/memory).  Disabled unless a port is given, loopback unless a
    // host is given.
    std::string capi_host = "127.0.0.1";
    int capi_port = 0;
    std::string capi_token;
    // vision projector GGUF; empty disables image input
    std::string mmproj_path;
    // audio tower GGUF; empty disables audio input
    std::string audio_mmproj_path;
    // video encode limits
    int max_video_frames = 16;
    int max_video_side = 768;
};

int serve(engine & e, const server_config & cfg);

} // namespace si
