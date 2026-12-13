import numpy as np
import pytest
from skimage.draw import polygon_perimeter
from skimage.measure import find_contours, label
from skimage.segmentation import expand_labels
from scipy.ndimage import binary_fill_holes
from bats_client.utils.compute4mask import Compute4Mask


@pytest.fixture
def sample_data():
    instance_mask = np.array(
        [
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [2, 2, 0, 0, 0],
            [0, 0, 3, 3, 0],
        ]
    )
    labels_mask = np.array(
        [
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [2, 2, 0, 0, 0],
            [0, 0, 1, 1, 0],
        ]
    )
    return instance_mask, labels_mask


def test_get_unique_objects(sample_data):
    instance_mask, _ = sample_data
    unique_objects = Compute4Mask.get_unique_objects(instance_mask)
    assert unique_objects == [1, 2, 3]


def test_get_unique_objects_without_background():
    # every pixel belongs to an object, so no value may be dropped as background
    instance_mask = np.array([[1, 2], [2, 1]])
    assert Compute4Mask.get_unique_objects(instance_mask) == [1, 2]
    # both objects consist of two diagonal pixels, i.e. two connected components each
    assert Compute4Mask.assert_connected_objects(instance_mask) == (True, [1, 2])
    class_mask = np.array([[1, 1], [2, 2]])
    assert Compute4Mask.assert_num_classes(np.stack([instance_mask, class_mask]), 1)


def test_get_contours(sample_data):
    instance_mask, _ = sample_data
    contour_mask = Compute4Mask.get_contours(instance_mask)
    assert contour_mask.shape == instance_mask.shape
    assert contour_mask[0, 1] == 1  # randomly check a contour location is present


def test_add_contour(sample_data):
    instance_mask, labels_mask = sample_data
    contours_mask = Compute4Mask.get_contours(instance_mask, contours_level=0.1)
    labels_mask_wo_contour = np.copy(labels_mask)
    labels_mask_wo_contour[contours_mask != 0] = 0
    updated_labels_mask = Compute4Mask.add_contour(
        labels_mask_wo_contour, instance_mask
    )
    assert np.array_equal(updated_labels_mask[:3], labels_mask[:3])


def test_compute_new_instance_mask(sample_data):
    instance_mask, labels_mask = sample_data
    labels_mask[labels_mask == 1] = 0
    updated_instance_mask = Compute4Mask.compute_new_instance_mask(
        labels_mask, instance_mask
    )
    assert list(np.unique(updated_instance_mask)) == [0, 2]


def test_compute_new_labels_mask_obj_added(sample_data):
    instance_mask, labels_mask = sample_data
    original_instance_mask = np.copy(instance_mask)
    instance_mask[0, 0] = 4
    old_instances = Compute4Mask.get_unique_objects(original_instance_mask)
    new_labels_mask = Compute4Mask.compute_new_labels_mask(
        labels_mask, instance_mask, original_instance_mask, old_instances
    )
    assert new_labels_mask[0, 0] == 4


def test_compute_new_labels_mask_obj_erased(sample_data):
    instance_mask, labels_mask = sample_data
    original_instance_mask = np.copy(instance_mask)
    instance_mask[0] = 0
    old_instances = Compute4Mask.get_unique_objects(original_instance_mask)
    new_labels_mask = Compute4Mask.compute_new_labels_mask(
        labels_mask, instance_mask, original_instance_mask, old_instances
    )
    assert np.all(new_labels_mask[0]) == 0
    assert np.array_equal(new_labels_mask[1:], labels_mask[1:])


def test_compute_new_labels_mask_obj_added(sample_data):
    instance_mask, labels_mask = sample_data
    original_instance_mask = np.copy(instance_mask)
    instance_mask[:, -1] = 1
    old_instances = Compute4Mask.get_unique_objects(original_instance_mask)
    new_labels_mask = Compute4Mask.compute_new_labels_mask(
        labels_mask, instance_mask, original_instance_mask, old_instances
    )
    assert np.all(new_labels_mask[:, -1]) == 1


def assert_consistent_labels(sample_data):
    instance_mask, labels_mask = sample_data
    user_annot_error, mask_mismatch_error, faulty_ids_annot, faulty_ids_missmatch = (
        Compute4Mask.assert_consistent_labels(sample_data)
    )
    assert user_annot_error == False
    assert mask_mismatch_error == False
    assert len(faulty_ids_annot) == len(faulty_ids_missmatch) == 0
    instance_mask[instance_mask == 3] = 1
    labels_mask[1, 2] = 2
    user_annot_error, mask_mismatch_error, faulty_ids_annot, faulty_ids_missmatch = (
        Compute4Mask.assert_consistent_labels(np.stack(instance_mask, labels_mask))
    )
    assert user_annot_error == True
    assert mask_mismatch_error == True
    assert len(faulty_ids_annot) == 1
    assert faulty_ids_annot[0] == 1
    assert len(faulty_ids_missmatch) == 1
    assert faulty_ids_missmatch[0] == 1


# ---------------------------------------------------------------------------
# Equivalence tests: the bounding-box implementations in Compute4Mask must give
# exactly the same results as the original per-label, full-image implementations
# below (kept here only as a reference).
# ---------------------------------------------------------------------------

def _reference_unique_objects(mask):
    return list(np.unique(mask)[1:])


def _reference_get_contours(instance_mask, contours_level=None):
    contour_mask = np.zeros_like(instance_mask)
    for instance_id in _reference_unique_objects(instance_mask):
        single_obj_mask = np.zeros_like(instance_mask)
        single_obj_mask[instance_mask == instance_id] = 1
        try:
            contours = find_contours(single_obj_mask, contours_level)
            if len(contours) > 1:
                contour_sizes = [contour.shape[0] for contour in contours]
                contour = contours[contour_sizes.index(max(contour_sizes))].astype(int)
            else:
                contour = contours[0]
            rr, cc = polygon_perimeter(contour[:, 0], contour[:, 1], contour_mask.shape)
            contour_mask[rr, cc] = instance_id
        except Exception:
            pass
    return contour_mask


def _reference_add_contour(labels_mask, instance_mask):
    labels_mask_with_contours = labels_mask.copy()
    for instance_id in _reference_unique_objects(instance_mask):
        single_instance_labeled = label(instance_mask == instance_id, connectivity=1)
        for i in range(1, single_instance_labeled.max() + 1):
            component_mask = single_instance_labeled == i
            class_vals, counts = np.unique(labels_mask[component_mask], return_counts=True)
            if len(class_vals) == 0:
                continue
            class_id = class_vals[np.argmax(counts)]
            if class_id == 0:
                continue
            labels_mask_with_contours[component_mask] = class_id
    return labels_mask_with_contours


def _reference_compute_new_labels_mask(labels_mask, instance_mask, original_instance_mask, old_instances):
    new_labels_mask = np.zeros_like(labels_mask, dtype=labels_mask.dtype)
    for instance_id in np.unique(instance_mask):
        where_instance = np.where(instance_mask == instance_id)
        if instance_id == 0:
            continue
        elif instance_id not in old_instances:
            new_labels_mask[where_instance] = -1
        else:
            where_instance_orig = np.where(original_instance_mask == instance_id)
            num_classes = np.unique(labels_mask[where_instance])
            if len(num_classes) == 1:
                new_labels_mask[where_instance] = num_classes[0]
            else:
                old_class_id, counts = np.unique(labels_mask[where_instance_orig], return_counts=True)
                new_labels_mask[where_instance] = old_class_id[np.argmax(counts)]
    return new_labels_mask


def _reference_assert_connected_objects(mask):
    instance_mask = mask[0] if mask.ndim > 2 else mask
    faulty_ids_annot = []
    for instance_id in _reference_unique_objects(instance_mask):
        if np.unique(label(instance_mask == instance_id, connectivity=1)).shape[0] > 2:
            faulty_ids_annot.append(instance_id)
    return len(faulty_ids_annot) > 0, faulty_ids_annot


def _reference_assert_filled_objects(mask):
    instance_mask = mask[0] if mask.ndim > 2 else mask
    hole_masks = {}
    for instance_id in np.unique(instance_mask):
        if instance_id == 0:
            continue
        bin_mask = instance_mask == instance_id
        holes = binary_fill_holes(bin_mask) & ~bin_mask
        if np.any(holes):
            hole_masks[instance_id] = holes
    return len(hole_masks) > 0, hole_masks


def _random_instance_mask(seed, shape=(96, 96), n_objects=20, dtype=np.int32):
    """Seeded random instance mask with touching objects, objects on the image border,
    non-contiguous ids, objects with holes (also holes filled by another object) and
    objects split into several fragments."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(shape, dtype=np.int64)
    ids = rng.choice(np.arange(1, 5 * n_objects), size=n_objects, replace=False)
    seeds = rng.integers(0, shape, size=(n_objects, 2))
    seeds[:4] = [[0, 0], [0, shape[1] - 1], [shape[0] - 1, 0], [shape[0] - 1, shape[1] - 1]]
    mask[seeds[:, 0], seeds[:, 1]] = ids
    mask = expand_labels(mask, distance=int(rng.integers(4, 10)))
    # holes: background pixels and other objects enclosed by an object
    for obj_id in rng.choice(ids, size=4, replace=False):
        rows, cols = np.nonzero(mask == obj_id)
        if rows.size > 25:
            r, c = int(np.median(rows)), int(np.median(cols))
            mask[r, c] = rng.choice([0, ids[0]])
    ring_r, ring_c = rng.integers(10, shape[0] - 10, size=2)
    mask[ring_r - 4:ring_r + 5, ring_c - 4:ring_c + 5] = ids[1]
    mask[ring_r - 2:ring_r + 3, ring_c - 2:ring_c + 3] = ids[2]
    # disconnected fragments of the same object (also a diagonal-only touch)
    for _ in range(3):
        r, c = rng.integers(0, shape[0] - 3), rng.integers(0, shape[1] - 3)
        mask[r:r + 3, c:c + 3] = rng.choice(ids)
    r, c = rng.integers(0, shape[0] - 2, size=2)
    mask[r:r + 2, c:c + 2] = [[ids[3], 0], [0, ids[3]]]
    mask[shape[0] // 2, :] = 0  # make sure there is background
    return mask.astype(dtype)


def _special_instance_masks():
    masks = {"empty": np.zeros((32, 32), dtype=np.int32)}
    single = np.zeros((32, 32), dtype=np.int32)
    single[5:20, 8:25] = 7
    masks["single"] = single
    # single object spanning the whole image except a hole in the middle
    spanning = np.full((32, 32), 3, dtype=np.int32)
    spanning[16, 16] = 0
    masks["spanning_with_hole"] = spanning
    one_pixel = np.zeros((32, 32), dtype=np.int32)
    one_pixel[0, 31] = 2
    one_pixel[10, 10] = 5
    masks["one_pixel_objects"] = one_pixel
    return masks


_SEEDS = range(8)
_SPECIAL = _special_instance_masks()


def _random_class_mask(instance_mask, seed):
    rng = np.random.default_rng(seed)
    classes = rng.integers(1, 4, size=instance_mask.max() + 1)
    class_mask = np.where(instance_mask > 0, classes[instance_mask], 0).astype(np.int32)
    # some unassigned objects and some noise from user edits
    class_mask[np.isin(instance_mask, rng.choice(np.unique(instance_mask), size=2))] = -1
    noise = rng.random(instance_mask.shape) < 0.05
    class_mask[noise] = rng.integers(0, 4, size=noise.sum())
    return class_mask


def _all_instance_masks():
    yield from (pytest.param(_random_instance_mask(seed), id=f"random{seed}") for seed in _SEEDS)
    yield pytest.param(_random_instance_mask(100, dtype=np.uint16), id="random_uint16")
    yield pytest.param(_random_instance_mask(101, shape=(64, 128)), id="random_non_square")
    yield from (pytest.param(mask, id=name) for name, mask in _SPECIAL.items())


@pytest.mark.parametrize("instance_mask", list(_all_instance_masks()))
@pytest.mark.parametrize("contours_level", [None, 0.1, 0.8])
def test_get_contours_matches_reference(instance_mask, contours_level):
    expected = _reference_get_contours(instance_mask, contours_level)
    result = Compute4Mask.get_contours(instance_mask, contours_level=contours_level)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("instance_mask", list(_all_instance_masks()))
def test_add_contour_matches_reference(instance_mask):
    class_mask = _random_class_mask(instance_mask, seed=1)
    # what the user sees in the viewer: class mask without contour pixels
    display_class_mask = class_mask.copy()
    display_class_mask[_reference_get_contours(instance_mask, 0.8) != 0] = 0
    for labels_mask in (class_mask, display_class_mask):
        expected = _reference_add_contour(labels_mask, instance_mask)
        result = Compute4Mask.add_contour(labels_mask, instance_mask)
        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("seed", _SEEDS)
def test_compute_new_labels_mask_matches_reference(seed):
    rng = np.random.default_rng(seed)
    original_instance_mask = _random_instance_mask(seed)
    labels_mask = _random_class_mask(original_instance_mask, seed)
    ids = np.unique(original_instance_mask)[1:]
    # simulate user edits on the instance channel
    instance_mask = original_instance_mask.copy()
    instance_mask[instance_mask == rng.choice(ids)] = 0  # erase an object
    for _ in range(4):  # paint over neighbours / background with an existing id
        r, c = rng.integers(0, 90, size=2)
        instance_mask[r:r + 6, c:c + 6] = rng.choice(ids)
    r, c = rng.integers(0, 90, size=2)
    instance_mask[r:r + 5, c:c + 5] = original_instance_mask.max() + 3  # new object
    instance_mask[rng.integers(0, 96), :] = 0  # split objects
    old_instances = _reference_unique_objects(original_instance_mask)

    for instance in (instance_mask, original_instance_mask):
        expected = _reference_compute_new_labels_mask(
            labels_mask, instance, original_instance_mask, old_instances
        )
        result = Compute4Mask.compute_new_labels_mask(
            labels_mask, instance, original_instance_mask, old_instances
        )
        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("instance_mask", list(_all_instance_masks()))
def test_assert_connected_objects_matches_reference(instance_mask):
    class_mask = _random_class_mask(instance_mask, seed=2)
    for mask in (instance_mask, np.stack([instance_mask, class_mask])):
        expected_error, expected_ids = _reference_assert_connected_objects(mask)
        error, ids = Compute4Mask.assert_connected_objects(mask)
        assert error == expected_error
        assert ids == expected_ids


@pytest.mark.parametrize("instance_mask", list(_all_instance_masks()))
def test_assert_filled_objects_matches_reference(instance_mask):
    class_mask = _random_class_mask(instance_mask, seed=3)
    for mask in (instance_mask, np.stack([instance_mask, class_mask])):
        expected_has_holes, expected_holes = _reference_assert_filled_objects(mask)
        has_holes, holes = Compute4Mask.assert_filled_objects(mask)
        assert has_holes == expected_has_holes
        assert list(holes.keys()) == list(expected_holes.keys())
        for instance_id, hole_mask in holes.items():
            assert hole_mask.dtype == expected_holes[instance_id].dtype
            np.testing.assert_array_equal(hole_mask, expected_holes[instance_id])


def test_random_instance_masks_cover_edge_cases():
    """Make sure the random masks used above actually contain the cases we want to compare."""
    masks = [_random_instance_mask(seed) for seed in _SEEDS]
    assert any(_reference_assert_filled_objects(m)[0] for m in masks)
    assert any(_reference_assert_connected_objects(m)[0] for m in masks)
    for m in masks:
        assert 0 in m
        assert np.any(m[0]) and np.any(m[:, 0]) and np.any(m[-1]) and np.any(m[:, -1])
