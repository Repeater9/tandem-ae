#include "modes.hpp"
#include <stdexcept>

#include <mpi.h>
#include <cstdio>
#include <exception>
#include <string_view>

namespace {
struct Mode {
  std::string_view name;
  int ranks;
  int (*run)(int, char**);
};

constexpr Mode modes[] = {
    {"transfer", 2, runTransfer}, {"control", 2, runControl},
    {"overlap", 2, runOverlap}, {"reduction", 1, runReduction},
};
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int size, rank;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const std::string_view mode = argc > 1 ? argv[1] : "";
  int status = 1;
  try {
    for (const auto& entry : modes) {
      if (mode != entry.name) continue;
      MPI_Comm local;
      MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
      int localSize;
      MPI_Comm_size(local, &localSize);
      MPI_Comm_free(&local);
      if (size != entry.ranks || localSize != entry.ranks)
        throw std::runtime_error("incorrect rank count or ranks on different nodes");
      status = entry.run(argc - 1, argv + 1);
      break;
    }
    if (status && !rank) std::fprintf(stderr, "usage: tandem_profiler {transfer|reduction|overlap|control} [arguments]\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rank %d: %s\n", rank, e.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
  return status;
}
