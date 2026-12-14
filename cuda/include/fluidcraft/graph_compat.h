// Three CUDA graph calls whose argument lists changed in CUDA 13: the edge-data argument that CUDA 12.3 added as
// an option became part of the signature. These wrappers pass no edge data (default edges), the meaning the CUDA 12
// forms have, so that the sources build with the CUDA 12 and the CUDA 13 toolkits alike.

#pragma once

#include <cuda_runtime.h>

namespace fluidcraft {

inline cudaError_t capture_info(cudaStream_t stream, cudaStreamCaptureStatus* status, cudaGraph_t* graph,
                                const cudaGraphNode_t** deps, size_t* ndeps) {
#if CUDART_VERSION >= 13000
  return cudaStreamGetCaptureInfo(stream, status, nullptr, graph, deps, nullptr, ndeps);
#else
  return cudaStreamGetCaptureInfo(stream, status, nullptr, graph, deps, ndeps);
#endif
}

inline cudaError_t graph_add_node(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t ndeps,
                                  cudaGraphNodeParams* params) {
#if CUDART_VERSION >= 13000
  return cudaGraphAddNode(node, graph, deps, nullptr, ndeps, params);
#else
  return cudaGraphAddNode(node, graph, deps, ndeps, params);
#endif
}

inline cudaError_t update_capture_dependencies(cudaStream_t stream, cudaGraphNode_t* deps, size_t ndeps,
                                               unsigned int flags) {
#if CUDART_VERSION >= 13000
  return cudaStreamUpdateCaptureDependencies(stream, deps, nullptr, ndeps, flags);
#else
  return cudaStreamUpdateCaptureDependencies(stream, deps, ndeps, flags);
#endif
}

}  // namespace fluidcraft
