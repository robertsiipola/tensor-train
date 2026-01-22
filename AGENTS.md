# Repository guidelines

This is a python project for implementing the paper in `static/2410.19747v2.pdf`. The one requirement is that you should use the library `quimb` (https://quimb.readthedocs.io/en/latest/#) in your implementation.

The project uses `uv` for dependency management. Always use `uv` when install new packages. The agents are free to install any package they deem necessary.

For code quality use `ty` for type checking and `ruff` for formatting and linting.

# ExecPlans
 
When writing complex features or significant refactors, use an ExecPlan (as described in PLANS.md) from design to implementation. Store the plans in the .agent/ folder.



