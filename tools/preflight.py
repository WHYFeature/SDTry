from jsonschema import Draft202012Validator, SchemaError, ValidationError

from canonical import read_json
def validate(path, schema):
    try:
        rules = read_json(schema)
        Draft202012Validator.check_schema(rules)
        Draft202012Validator(rules).validate(read_json(path))
    except SchemaError as error:
        raise ValueError(f"{schema}: {error.message}") from error
    except ValidationError as error:
        field = ".".join(map(str, error.absolute_path)) or "<root>"
        raise ValueError(f"{path}: {field}: {error.message}") from error
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
