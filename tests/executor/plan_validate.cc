#include "ce/executor/execution_plan.hpp"
#include "execution_plan_internal.hpp"

#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
  try {
    if (argc < 2)
      throw std::runtime_error(
          "usage: ce_plan_validate <plan.json> [...]");
    for (int index = 1; index < argc; ++index) {
      ce::ExecutionPlan plan(argv[index]);
      const size_t messageBytes = plan.minMessageSize();
      size_t inputBytes = messageBytes;
      size_t outputBytes = messageBytes;
      if (plan.collective() == "reducescatter")
        outputBytes /= static_cast<size_t>(plan.rankCount());
      else if (plan.collective() == "allgather")
        inputBytes /= static_cast<size_t>(plan.rankCount());
      const bool exactAliasing =
          plan.bufferAliasing() == ce::BufferAliasing::Exact;
      ce::detail::validatePlanLowering(
          argv[index], inputBytes, outputBytes, 2, exactAliasing);
      std::cout << "VALID: " << argv[index] << " name="
                << plan.name() << " collective="
                << plan.collective() << " ranks="
                << plan.rankCount() << std::endl;
    }
  } catch (const std::exception& error) {
    std::cerr << "INVALID: " << error.what() << std::endl;
    return 1;
  }
  return 0;
}
