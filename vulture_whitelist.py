"""Whitelist framework-driven llm_runner symbols for Vulture."""

from llm_runner.cli import (
    invoke_command,
    invoke_main,
    providers_list_command,
    providers_list_main,
    run_command,
    run_main,
)
from llm_runner.contracts import (
    FinalOutput,
    ResponseTemplateSpec,
    RunTemplateSpec,
    StrictModel,
)

_ = run_command
_ = invoke_command
_ = providers_list_command
_ = run_main
_ = invoke_main
_ = providers_list_main

_ = StrictModel.model_config
_ = RunTemplateSpec.model_config

_ = FinalOutput.validate_output_shape
_ = ResponseTemplateSpec.validate_source
_ = RunTemplateSpec.validate_kind
