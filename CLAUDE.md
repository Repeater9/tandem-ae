## Build

When configuring the project with CMake, add the following two options:

- `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON` — generates `compile_commands.json` in the `build/` directory, used by LSP tools.
- `-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH` — instructs `nvcc` to generate architecture-specific code, which speeds up compilation. You need to determine the appropriate CUDA architecture based on the GPU(s) on your current machine.

## Run

When running MPI programs, add `--allow-run-as-root` if the current user is root.

## Experiment results

Keep experiment results under `./results` and group them by experiment objective.

## Language

Think and respond in English by default, even when the user's message is in
Chinese. Use Chinese for thinking and responses only when the user explicitly
requests it.

## Writing

For technical text, documentation, papers, and error or status messages, use the
`asd-ste100` skill. State the main point early. Explain unfamiliar concepts for
the reader's background. Keep the precision the reader needs to act on the text.
