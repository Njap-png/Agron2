import numpy as np

def rect_to_css(rect):
    return rect.top(), rect.right(), rect.bottom(), rect.left()

def trim_css_to_bounds(css, image_shape):
    top, right, bottom, left = css
    return (
        max(top, 0),
        min(right, image_shape[1]),
        min(bottom, image_shape[0]),
        max(left, 0),
    )

def face_distance(face_encodings, face_to_compare):
    if len(face_encodings) == 0:
        return np.empty((0))
    return np.linalg.norm(face_encodings - face_to_compare, axis=1)

class TestRect:
    def top(self): return 10
    def right(self): return 80
    def bottom(self): return 60
    def left(self): return 20

def run_tests():
    print("AGRON PYTHON FUNCTIONAL TESTS")
    print("-" * 40)

    # Test 1: Rectangle conversion
    result = rect_to_css(TestRect())
    assert result == (10, 80, 60, 20)
    print("PASS: Rectangle coordinate conversion")

    # Test 2: Image boundary clipping
    result = trim_css_to_bounds((-5, 120, 90, -10), (80, 100, 3))
    assert result == (0, 100, 80, 0)
    print("PASS: Image boundary clipping")

    # Test 3: Face encoding distance
    encodings = np.array([
        [0.0, 0.0, 0.0],
        [3.0, 4.0, 0.0]
    ])
    target = np.array([0.0, 0.0, 0.0])
    result = face_distance(encodings, target)
    assert np.allclose(result, [0.0, 5.0])
    print("PASS: Face encoding distance")

    # Test 4: Empty face encodings
    result = face_distance(np.empty((0, 3)), target)
    assert result.shape == (0,)
    print("PASS: Empty face encoding handling")

    print("-" * 40)
    print("RESULT: 4/4 TESTS PASSED")

if __name__ == "__main__":
    run_tests()
