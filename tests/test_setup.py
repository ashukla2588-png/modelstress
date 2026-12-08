import pytest


@pytest.mark.parametrize("module_name", ["modelstress", "cv2", "PIL", "numpy", "pandas"])
def test_module_imports(module_name):
    __import__(module_name)
