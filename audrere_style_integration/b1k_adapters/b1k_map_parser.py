"""
B1K Traversability Map Parser

Extracts obstacle and map boundary information from B1K's binary traversability maps.
Converts pixel-based occupancy maps to AUDR-compatible obstacle representations.
"""

import numpy as np
from PIL import Image
import cv2
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass


@dataclass
class MapInfo:
    """Container for map metadata and obstacle information"""
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    resolution: float  # meters per pixel
    obstacles_circles: List[Tuple[float, float, float]]  # (x, y, radius) in world coords
    obstacles_audr_format: List[Tuple[int, float, float, float]]  # (type, x, y, radius)
    binary_map: np.ndarray  # The original binary map (0=occupied, 255=free)
    map_size_pixels: Tuple[int, int]  # (height, width)


class B1KMapParser:
    """
    Parser for B1K traversability maps.

    Converts binary PNG traversability maps into obstacle representations
    suitable for path planning algorithms.
    """

    def __init__(self, map_resolution: float = 0.01):
        """
        Args:
            map_resolution: Meters per pixel (default: 0.01 as stored in B1K assets)
        """
        self.map_resolution = map_resolution

    def load_traversability_map(self, map_path: str) -> np.ndarray:
        """
        Load binary traversability map from PNG file.

        Args:
            map_path: Path to traversability map PNG

        Returns:
            Binary array where 0=occupied, 255=free
        """
        img = Image.open(map_path).convert('L')  # Convert to grayscale
        return np.array(img)

    def extract_map_bounds(self, binary_map: np.ndarray) -> Tuple[float, float, float, float]:
        """
        Extract world coordinate bounds from map dimensions.

        Args:
            binary_map: Binary occupancy map (0=occupied, 255=free)

        Returns:
            (x_min, x_max, y_min, y_max) in world coordinates (meters)
        """
        height, width = binary_map.shape

        # Map origin is at center of image
        half_width_m = (width / 2.0) * self.map_resolution
        half_height_m = (height / 2.0) * self.map_resolution

        x_min = -half_width_m
        x_max = half_width_m
        y_min = -half_height_m
        y_max = half_height_m

        return x_min, x_max, y_min, y_max

    def world_to_pixel(self, world_xy: np.ndarray, map_shape: Tuple[int, int]) -> np.ndarray:
        """
        Convert world coordinates to pixel coordinates.

        Args:
            world_xy: (N, 2) array of (x, y) world coordinates in meters
            map_shape: (height, width) of the map

        Returns:
            (N, 2) array of (row, col) pixel coordinates
        """
        world_xy = np.atleast_2d(world_xy)
        height, width = map_shape

        # Convert to pixel space (origin at center)
        pixel_xy = world_xy / self.map_resolution + np.array([width / 2.0, height / 2.0])

        # Flip y-axis (row increases downward in image)
        pixel_coords = np.zeros_like(pixel_xy, dtype=int)
        pixel_coords[:, 0] = height - pixel_xy[:, 1].astype(int)  # row
        pixel_coords[:, 1] = pixel_xy[:, 0].astype(int)  # col

        return pixel_coords

    def pixel_to_world(self, pixel_rc: np.ndarray, map_shape: Tuple[int, int]) -> np.ndarray:
        """
        Convert pixel coordinates to world coordinates.

        Args:
            pixel_rc: (N, 2) array of (row, col) pixel coordinates
            map_shape: (height, width) of the map

        Returns:
            (N, 2) array of (x, y) world coordinates in meters
        """
        pixel_rc = np.atleast_2d(pixel_rc)
        height, width = map_shape

        # Flip y-axis back
        pixel_xy = np.zeros_like(pixel_rc, dtype=float)
        pixel_xy[:, 0] = pixel_rc[:, 1]  # col → x
        pixel_xy[:, 1] = height - pixel_rc[:, 0]  # row → y (flipped)

        # Convert to world coordinates (origin at center)
        world_xy = (pixel_xy - np.array([width / 2.0, height / 2.0])) * self.map_resolution

        return world_xy

    def extract_obstacles_as_circles(
        self,
        binary_map: np.ndarray,
        min_obstacle_area: int = 100,
        erosion_radius: int = 2
    ) -> List[Tuple[float, float, float]]:
        """
        Extract obstacles from binary map and approximate as circles.

        This method:
        1. Finds connected components in occupied regions
        2. Fits circles to each component
        3. Returns circle parameters in world coordinates

        Args:
            binary_map: Binary occupancy map (0=occupied, 255=free)
            min_obstacle_area: Minimum area in pixels to consider as obstacle
            erosion_radius: Erode obstacles to get interior (reduces noise)

        Returns:
            List of (x, y, radius) tuples in world coordinates
        """
        # Invert map: 255=occupied, 0=free for easier processing
        occupied = (binary_map == 0).astype(np.uint8) * 255

        # Optional erosion to clean up noise
        if erosion_radius > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion_radius*2+1, erosion_radius*2+1))
            occupied = cv2.erode(occupied, kernel)

        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(occupied, connectivity=8)

        obstacles = []
        for i in range(1, num_labels):  # Skip background (label 0)
            area = stats[i, cv2.CC_STAT_AREA]

            if area < min_obstacle_area:
                continue

            # Get centroid in pixel coordinates
            centroid_pixel = centroids[i]  # (col, row)

            # Convert to world coordinates
            centroid_world = self.pixel_to_world(
                np.array([[centroid_pixel[1], centroid_pixel[0]]]),  # (row, col)
                binary_map.shape
            )[0]

            # Estimate radius from area (assume roughly circular)
            radius_pixels = np.sqrt(area / np.pi)
            radius_world = radius_pixels * self.map_resolution

            obstacles.append((centroid_world[0], centroid_world[1], radius_world))

        return obstacles

    def obstacles_to_audr_format(
        self,
        obstacles_circles: List[Tuple[float, float, float]]
    ) -> List[Tuple[int, float, float, float]]:
        """
        Convert obstacle list to AUDR format.

        AUDR format: (type, x, y, radius)
        - type=0 for circles
        - type=1 for squares (side=sqrt(2)*radius)

        Args:
            obstacles_circles: List of (x, y, radius) tuples

        Returns:
            List of (type, x, y, radius) tuples in AUDR format
        """
        # For now, represent all obstacles as circles (type=0)
        return [(0, x, y, r) for x, y, r in obstacles_circles]

    def create_grid_based_obstacles(
        self,
        binary_map: np.ndarray,
        grid_resolution: float = 0.5
    ) -> List[Tuple[int, float, float, float]]:
        """
        Alternative method: Create obstacles on a regular grid.

        This samples the map at regular intervals and creates circular
        obstacles for occupied cells. More systematic than connected components.

        Args:
            binary_map: Binary occupancy map
            grid_resolution: Spacing between grid points in meters

        Returns:
            List of obstacles in AUDR format
        """
        height, width = binary_map.shape
        x_min, x_max, y_min, y_max = self.extract_map_bounds(binary_map)

        # Create grid of sample points
        x_points = np.arange(x_min, x_max, grid_resolution)
        y_points = np.arange(y_min, y_max, grid_resolution)

        obstacles = []
        for x in x_points:
            for y in y_points:
                # Convert to pixel coordinates
                pixel = self.world_to_pixel(np.array([[x, y]]), binary_map.shape)[0]
                row, col = pixel

                # Check bounds
                if 0 <= row < height and 0 <= col < width:
                    # If this pixel is occupied, create obstacle
                    if binary_map[row, col] == 0:
                        radius = grid_resolution / 2.0
                        obstacles.append((0, x, y, radius))

        return obstacles

    def parse_map(
        self,
        map_path: str,
        obstacle_extraction_method: str = 'circles',
        **kwargs
    ) -> MapInfo:
        """
        Complete pipeline: Load map and extract all relevant information.

        Args:
            map_path: Path to traversability map PNG
            obstacle_extraction_method: 'circles' or 'grid'
            **kwargs: Additional arguments for obstacle extraction methods

        Returns:
            MapInfo object with all extracted data
        """
        # Load map
        binary_map = self.load_traversability_map(map_path)

        # Extract bounds
        x_min, x_max, y_min, y_max = self.extract_map_bounds(binary_map)

        # Extract obstacles
        if obstacle_extraction_method == 'circles':
            obstacles_circles = self.extract_obstacles_as_circles(binary_map, **kwargs)
            obstacles_audr = self.obstacles_to_audr_format(obstacles_circles)
        elif obstacle_extraction_method == 'grid':
            obstacles_audr = self.create_grid_based_obstacles(binary_map, **kwargs)
            # Convert back to circle format for consistency
            obstacles_circles = [(x, y, r) for _, x, y, r in obstacles_audr]
        else:
            raise ValueError(f"Unknown method: {obstacle_extraction_method}")

        return MapInfo(
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            resolution=self.map_resolution,
            obstacles_circles=obstacles_circles,
            obstacles_audr_format=obstacles_audr,
            binary_map=binary_map,
            map_size_pixels=binary_map.shape
        )

    def visualize_obstacles(
        self,
        map_info: MapInfo,
        output_path: Optional[str] = None,
        show_circles: bool = True
    ) -> np.ndarray:
        """
        Visualize the extracted obstacles on the map.

        Args:
            map_info: MapInfo object from parse_map()
            output_path: Optional path to save visualization
            show_circles: Whether to overlay extracted circles

        Returns:
            RGB visualization image
        """
        import matplotlib.pyplot as plt

        # Create RGB version of map
        viz = cv2.cvtColor(map_info.binary_map, cv2.COLOR_GRAY2RGB)

        if show_circles:
            for x, y, r in map_info.obstacles_circles:
                # Convert to pixel coordinates
                pixel = self.world_to_pixel(
                    np.array([[x, y]]),
                    map_info.map_size_pixels
                )[0]

                radius_pixels = int(r / self.map_resolution)

                # Draw circle
                cv2.circle(
                    viz,
                    (pixel[1], pixel[0]),  # (col, row) for cv2
                    radius_pixels,
                    (255, 0, 0),  # Red
                    2
                )

        if output_path:
            cv2.imwrite(output_path, viz)

        return viz


# Convenience function
def parse_b1k_map(
    map_path: str,
    resolution: float = 0.01,
    method: str = 'circles',
    **kwargs
) -> MapInfo:
    """
    Convenience function to parse a B1K traversability map.

    Args:
        map_path: Path to floor_trav_*.png file
        resolution: Meters per pixel (default: 0.01)
        method: 'circles' or 'grid'
        **kwargs: Additional arguments for obstacle extraction

    Returns:
        MapInfo object

    Example:
        >>> map_info = parse_b1k_map(
        ...     '/datasets/behavior-1k-assets/scenes/Beechwood_1_int/layout/floor_trav_0.png'
        ... )
        >>> print(f"Map bounds: x=[{map_info.x_min}, {map_info.x_max}], "
        ...       f"y=[{map_info.y_min}, {map_info.y_max}]")
        >>> print(f"Found {len(map_info.obstacles_circles)} obstacles")
    """
    parser = B1KMapParser(map_resolution=resolution)
    return parser.parse_map(map_path, obstacle_extraction_method=method, **kwargs)


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) < 2:
        print("Usage: python b1k_map_parser.py <path_to_trav_map.png>")
        sys.exit(1)

    map_path = sys.argv[1]

    print(f"Parsing map: {map_path}")
    map_info = parse_b1k_map(map_path, method='circles', min_obstacle_area=100)

    print(f"\nMap Information:")
    print(f"  Bounds: x=[{map_info.x_min:.2f}, {map_info.x_max:.2f}], "
          f"y=[{map_info.y_min:.2f}, {map_info.y_max:.2f}]")
    print(f"  Resolution: {map_info.resolution} m/pixel")
    print(f"  Size: {map_info.map_size_pixels}")
    print(f"  Obstacles: {len(map_info.obstacles_circles)} circles extracted")

    if len(map_info.obstacles_circles) > 0:
        print(f"\nFirst 5 obstacles (AUDR format):")
        for obs in map_info.obstacles_audr_format[:5]:
            type_str = "circle" if obs[0] == 0 else "square"
            print(f"  ({obs[0]}, {obs[1]:.3f}, {obs[2]:.3f}, {obs[3]:.3f}) - {type_str}")

    # Save visualization
    parser = B1KMapParser(map_resolution=0.01)
    viz_path = map_path.replace('.png', '_obstacles_viz.png')
    parser.visualize_obstacles(map_info, output_path=viz_path, show_circles=True)
    print(f"\nVisualization saved to: {viz_path}")
