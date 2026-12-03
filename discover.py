# discover.py  -  prints every class and function your teammates wrote in core/
# Run from the project folder:   python discover.py

import importlib
import inspect

for name in ["loader", "cleaning", "analysis", "model", "pipeline"]:
    try:
        module = importlib.import_module(f"core.{name}")
    except Exception as error:
        print(f"!! Could not open core/{name}.py -> {error}")
        continue
    print("=" * 60)
    print(f"FILE: core/{name}.py")
    for member_name, obj in inspect.getmembers(module):
        if inspect.isclass(obj) and obj.__module__ == module.__name__:
            print(f"  CLASS {member_name}")
            for method_name, method in inspect.getmembers(obj, inspect.isfunction):
                print(f"      method: {method_name}{inspect.signature(method)}")
        elif inspect.isfunction(obj) and obj.__module__ == module.__name__:
            print(f"  FUNCTION {member_name}{inspect.signature(obj)}")
