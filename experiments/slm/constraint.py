"""Generation-only schema. The independent business validator and scorer stay unchanged."""

import hashlib
import json
from importlib.metadata import version

from operations.intent import CONTRACT


def generation_schema():
    schema = CONTRACT.json_schema()
    defs = schema["$defs"]
    branches = []
    for ref in schema["anyOf"]:
        branch = defs[ref["$ref"].split("/")[-1]]
        fields = branch["properties"]
        branch["required"] = list(fields)
        if "arguments" in fields:
            args = defs[fields["arguments"]["$ref"].split("/")[-1]]
            args["properties"] = {key: args["properties"][key] for key in args["required"]}
            if "as_of_date" in args["properties"]:
                args["properties"]["as_of_date"] = {
                    "type": "string",
                    "pattern": r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$",
                }
            fields["arguments"] = args
        branches.append(branch)
    return {"anyOf": branches}


def parser(schema):
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.characterlevelparser import CharacterLevelParserConfig

    return JsonSchemaParser(schema, config=CharacterLevelParserConfig(force_json_field_order=True))


def build_constraint(tokenizer):
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data,
        build_transformers_prefix_allowed_tokens_fn,
    )

    schema = generation_schema()
    tokens = build_token_enforcer_tokenizer_data(tokenizer)

    def fresh():
        return build_transformers_prefix_allowed_tokens_fn(tokens, parser(schema))

    return fresh, dict(
        engine="lm-format-enforcer",
        version=version("lm-format-enforcer"),
        forced_field_order=True,
        schema_sha256=hashlib.sha256(json.dumps(schema).encode()).hexdigest(),
    )
