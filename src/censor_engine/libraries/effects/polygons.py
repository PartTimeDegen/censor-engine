import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, sobel
from scipy.spatial import Voronoi  # type: ignore
from shapely.geometry import Polygon, box

from censor_engine.libraries.effects._default_args import (
    OUTLINE_COLOUR,
    OUTLINE_WIDTH,
    POINT_DENSITY,
    SEED,
    SIZE,
)
from censor_engine.libraries.registries import EffectRegistry
from censor_engine.models.libraries.effects.effects import PolygonEffect
from censor_engine.models.libraries.effects.schemas.schemas import (
    EffectContext,
)
from censor_engine.structs.colours import TypeColour
from censor_engine.typing import Image


@EffectRegistry.register()
class TriangleGrid(PolygonEffect):
    def generate_effect(  # type: ignore
        self,
        effect_context: EffectContext,
        *,
        size: int = SIZE,
        point_density: int = POINT_DENSITY,
        outline_width: int = OUTLINE_WIDTH,
        outline_colour: TypeColour = OUTLINE_COLOUR,
        seed: int = SEED,
    ) -> Image:
        # Transfer Variable
        self.size = size

        return self.helper.generate_polygons(
            effect_context,
            outline_width,
            outline_colour,
            self._polygon_function,
        )

    def _polygon_function(self, width: int, height: int) -> list[np.ndarray]:  # type: ignore
        # Helper Variables
        size = self.size

        # Sized Shape Arrays
        polygon_templates = (
            self.helper.shape_templates.TRIANGLE_A * size,
            self.helper.shape_templates.TRIANGLE_B * size,
        )

        # Get Polygons
        return [
            polygon + np.array((x, y), dtype=np.int32)
            for y in range(0, height, size)
            for x in range(0, width, size)
            for polygon in polygon_templates
        ]


@EffectRegistry.register()
class RandomTriangleGrid(PolygonEffect):
    def generate_effect(  # type: ignore
        self,
        effect_context: EffectContext,
        *,
        size: int = SIZE,
        outline_width: int = OUTLINE_WIDTH,
        outline_colour: TypeColour = OUTLINE_COLOUR,
        seed: int = SEED,
    ) -> Image:
        # Transfer Variable
        self.size = size
        self.rng = np.random.default_rng(seed)

        return self.helper.generate_polygons(
            effect_context,
            outline_width,
            outline_colour,
            self._polygon_function,
        )

    def _polygon_function(  # type: ignore
        self,
        width: int,
        height: int,
    ) -> list[np.ndarray]:

        size = self.size

        polygon_template_pairs = (
            (
                self.helper.shape_templates.TRIANGLE_A * size,
                self.helper.shape_templates.TRIANGLE_B * size,
            ),
            (
                self.helper.shape_templates.TRIANGLE_C * size,
                self.helper.shape_templates.TRIANGLE_D * size,
            ),
        )

        return [
            poly
            for y in range(0, height, size)
            for x in range(0, width, size)
            for poly in polygon_template_pairs[self.rng.random() > 0.5]  # noqa: PLR2004
            + np.array([x, y], dtype=np.int32)
        ]


@EffectRegistry.register()
class LloydCrystallise(PolygonEffect):
    def generate_effect(  # type: ignore
        self,
        effect_context: EffectContext,
        *,
        point_density: int = POINT_DENSITY,
        outline_width: int = OUTLINE_WIDTH,
        outline_colour: TypeColour = OUTLINE_COLOUR,
        seed: int = SEED,
        iterations: int = 3,
    ) -> Image:
        # Transfer Variables
        self.point_density = point_density
        self.rng = np.random.default_rng(seed)
        self.iterations = iterations

        # Generate Information Density Map
        source = effect_context.image.astype(np.float32)

        if source.ndim == 3:
            source = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)

        gx = sobel(source, axis=1)
        gy = sobel(source, axis=0)

        detail = np.sqrt(gx**2 + gy**2)

        # Smooth detail map to avoid excessive point clustering
        detail = gaussian_filter(detail, sigma=4)

        # Normalise
        detail /= detail.max() + 1e-8

        # Keep some baseline density in smooth areas
        self.detail_map = 0.1 + detail

        return self.helper.generate_polygons(
            effect_context,
            outline_width,
            outline_colour,
            self._polygon_function,
        )

    def _voronoi_finite_polygons_2d(self, vor, radius=None):
        if vor.points.shape[1] != 2:
            raise ValueError("Requires 2D input")

        new_regions = []
        new_vertices = vor.vertices.tolist()

        centre = vor.points.mean(axis=0)

        if radius is None:
            radius = np.ptp(vor.points, axis=0).max() * 2

        all_ridges = {}

        for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
            all_ridges.setdefault(p1, []).append((p2, v1, v2))
            all_ridges.setdefault(p2, []).append((p1, v1, v2))

        for p1, region_index in enumerate(vor.point_region):
            region = vor.regions[region_index]

            if all(v >= 0 for v in region):
                new_regions.append(region)
                continue

            ridges = all_ridges[p1]
            new_region = [v for v in region if v >= 0]

            for p2, v1, v2 in ridges:
                if v1 >= 0 and v2 >= 0:
                    continue

                v = v1 if v1 >= 0 else v2

                tangent = vor.points[p2] - vor.points[p1]
                tangent /= np.linalg.norm(tangent)

                normal = np.array([-tangent[1], tangent[0]])

                midpoint = vor.points[[p1, p2]].mean(axis=0)
                direction = np.sign(np.dot(midpoint - centre, normal)) * normal

                far_point = vor.vertices[v] + direction * radius

                new_vertices.append(far_point.tolist())
                new_region.append(len(new_vertices) - 1)

            vertices = np.asarray([new_vertices[v] for v in new_region])

            centroid = vertices.mean(axis=0)
            angles = np.arctan2(
                vertices[:, 1] - centroid[1],
                vertices[:, 0] - centroid[0],
            )

            new_region = np.array(new_region)[np.argsort(angles)]

            new_regions.append(new_region.tolist())

        return new_regions, np.asarray(new_vertices)

    def _clip_polygon(self, poly, width, height):
        """Clip polygon to image boundaries."""

        def clip(points, inside, intersect):
            if not points:
                return []

            output = []
            previous = points[-1]
            previous_inside = inside(previous)

            for current in points:
                current_inside = inside(current)

                if current_inside:
                    if not previous_inside:
                        output.append(intersect(previous, current))
                    output.append(current)

                elif previous_inside:
                    output.append(intersect(previous, current))

                previous = current
                previous_inside = current_inside

            return output

        poly = [tuple(p) for p in poly]

        # Left
        poly = clip(
            poly,
            lambda p: p[0] >= 0,
            lambda a, b: (0, a[1] + (b[1] - a[1]) * (-a[0]) / (b[0] - a[0])),
        )

        # Right
        poly = clip(
            poly,
            lambda p: p[0] <= width,
            lambda a, b: (
                width,
                a[1] + (b[1] - a[1]) * (width - a[0]) / (b[0] - a[0]),
            ),
        )

        # Top
        poly = clip(
            poly,
            lambda p: p[1] >= 0,
            lambda a, b: (
                a[0] + (b[0] - a[0]) * (-a[1]) / (b[1] - a[1]),
                0,
            ),
        )

        # Bottom
        poly = clip(
            poly,
            lambda p: p[1] <= height,
            lambda a, b: (
                a[0] + (b[0] - a[0]) * (height - a[1]) / (b[1] - a[1]),
                height,
            ),
        )

        return np.asarray(poly)

    def _polygon_function(  # type: ignore
        self,
        width: int,
        height: int,
    ) -> list[np.ndarray]:

        # Generate points according to information density
        probabilities = self.detail_map.ravel().astype(np.float64)
        probabilities /= probabilities.sum()

        indices = self.rng.choice(
            probabilities.size,
            size=self.point_density,
            replace=False,
            p=probabilities,
        )

        y, x = np.unravel_index(indices, self.detail_map.shape)

        rdm_pts = np.column_stack((x, y)).astype(np.float32)

        # Lloyd relaxation
        for _ in range(self.iterations):
            vor = Voronoi(rdm_pts)

            regions, vertices = self._voronoi_finite_polygons_2d(vor)

            relaxed = []

            for region in regions:
                polygon = self._clip_polygon(
                    vertices[region],
                    width,
                    height,
                )

                if len(polygon) < 3:
                    continue

                # Calculate polygon centroid
                x = polygon[:, 0]
                y = polygon[:, 1]

                cross = x * np.roll(y, -1) - np.roll(x, -1) * y

                area = cross.sum()

                if abs(area) < 1e-8:
                    relaxed.append(rdm_pts[len(relaxed)])
                    continue

                cx = ((x + np.roll(x, -1)) * cross).sum() / (3 * area)

                cy = ((y + np.roll(y, -1)) * cross).sum() / (3 * area)

                # Calculate information-weighted centroid
                px = np.clip(
                    np.round(polygon[:, 0]).astype(int),
                    0,
                    width - 1,
                )

                py = np.clip(
                    np.round(polygon[:, 1]).astype(int),
                    0,
                    height - 1,
                )

                weights = self.detail_map[py, px]

                if weights.sum() > 0:
                    cx = np.average(px, weights=weights)
                    cy = np.average(py, weights=weights)

                relaxed.append([cx, cy])

            rdm_pts = np.asarray(relaxed, dtype=np.float32)

        # Generate final polygons
        vor = Voronoi(rdm_pts)

        regions, vertices = self._voronoi_finite_polygons_2d(vor)

        polygons = []

        for region in regions:
            polygon = self._clip_polygon(
                vertices[region],
                width,
                height,
            )

            if len(polygon) < 3:
                continue

            polygons.append(np.asarray(polygon, dtype=np.int32))

        return polygons
