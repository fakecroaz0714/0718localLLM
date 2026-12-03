"""Bounded expression interpreter, not a Python or shell execution sandbox."""
import ast
import math
import operator


class CalculationError(ValueError):
    pass


def run_calculation(source):
    if not isinstance(source, str) or not source.strip() or len(source) > 4096:
        raise CalculationError("Enter up to 4,096 characters of calculation code.")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise CalculationError("Syntax error: " + str(exc)) from exc
    if sum(1 for _ in ast.walk(tree)) > 200:
        raise CalculationError("Calculation is too complex.")
    values, output = {}, []
    operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                  ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
                  ast.Pow: operator.pow}

    def bounded(value):
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise CalculationError("Only numbers and short text are supported.")
        if isinstance(value, int) and value.bit_length() > 512:
            raise CalculationError("Integer exceeds calculation limit.")
        if isinstance(value, float) and not math.isfinite(value):
            raise CalculationError("Non-finite numbers are unsupported.")
        if isinstance(value, str) and len(value) > 4096:
            raise CalculationError("Text exceeds calculation limit.")
        return value

    def expression(node):
        if isinstance(node, ast.Constant):
            return bounded(node.value)
        if isinstance(node, ast.Name) and node.id in values:
            return values[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = expression(node.operand)
            if not isinstance(value, (int, float)):
                raise CalculationError("Unary operators require numbers.")
            return bounded(value if isinstance(node.op, ast.UAdd) else -value)
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            left, right = expression(node.left), expression(node.right)
            if isinstance(left, str) or isinstance(right, str):
                if not isinstance(node.op, ast.Add) or not isinstance(left, str) or not isinstance(right, str):
                    raise CalculationError("Text supports concatenation only.")
            if isinstance(node.op, ast.Pow) and (not isinstance(right, (int, float)) or abs(right) > 12):
                raise CalculationError("Exponent must be between -12 and 12.")
            return bounded(operations[type(node.op)](left, right))
        raise CalculationError("Unsupported expression. Imports, calls, file/network access and loops are unavailable.")

    try:
        for statement in tree.body:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(
                    statement.targets[0], ast.Name):
                name = statement.targets[0].id
                if name.startswith("_") or name == "print":
                    raise CalculationError("Reserved variable name.")
                values[name] = expression(statement.value)
            elif isinstance(statement, ast.Expr):
                value = statement.value
                if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "print":
                    if value.keywords or len(value.args) > 10:
                        raise CalculationError("Print supports at most ten positional values.")
                    output.append(" ".join(str(expression(arg)) for arg in value.args))
                else:
                    output.append(str(expression(value)))
            else:
                raise CalculationError("Only assignments, arithmetic expressions and print are supported.")
        if sum(len(line) for line in output) > 12000:
            raise CalculationError("Output exceeds the limit.")
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise CalculationError(str(exc)) from exc
    return dict(output="\n".join(output), engine="bounded_arithmetic_v1",
                notice="Calculated locally. General Python, shell and application execution are unavailable.")
