# main.py
# This script reads gridded data from a NetCDF file, handles missing values
# using a two-step fill-then-spline process, and generates a side-by-side
# comparison of the data before and after interpolation.

# Make sure you have the required libraries installed:
# pip install netCDF4 numpy scipy matplotlib

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata, RectBivariateSpline

def plot_spline_interpolated_map(file_path):
    """
    Reads a NetCDF file, fills missing data using a robust method, applies a
    cubic spline interpolation, and plots the result side-by-side with the original data.

    Args:
        file_path (str): The path to the NetCDF file.
    """
    try:
        # 1. Open and read the NetCDF file
        # =================================
        print(f"Reading data from '{file_path}'...")
        with nc.Dataset(file_path, 'r') as dataset:
            lat = dataset.variables['latitude'][:]
            lon = dataset.variables['longitude'][:]
            surface_pressure = dataset.variables['sp'][0, :, :]

        # Ensure latitude is in ascending order for interpolation functions
        if lat[0] > lat[-1]:
            lat = lat[::-1]
            surface_pressure = surface_pressure[::-1, :]
            print("Reversed latitude and data arrays to be in ascending order.")
        print("Data successfully extracted.")

        # 2. Step 1: Fill Gaps in the Original Grid using 'nearest'
        # =========================================================
        print("Step 1: Filling gaps in the original data grid using 'nearest' neighbor...")
        lon_grid, lat_grid = np.meshgrid(lon, lat)
        valid_data_mask = ~np.ma.getmask(surface_pressure)
        points = np.vstack((lon_grid[valid_data_mask], lat_grid[valid_data_mask])).T
        values = surface_pressure[valid_data_mask]

        # CORRECTION: Use 'nearest' method for griddata. This is robust and guaranteed
        # to fill all missing points, preventing NaNs from being passed to the spline.
        filled_pressure = griddata(points, values, (lon_grid, lat_grid), method='nearest')
        print("Gaps filled successfully.")

        # 3. Step 2: Apply Cubic Spline Interpolation for Smoothing
        # =========================================================
        print("Step 2: Applying cubic spline interpolation for high-resolution smoothing...")
        # Now that we have a complete, NaN-free grid, we can create the spline.
        interp_spline = RectBivariateSpline(lat, lon, filled_pressure, kx=3, ky=3)

        # Create a new, high-resolution grid for a smooth plot
        lat_new = np.linspace(lat.min(), lat.max(), 500)
        lon_new = np.linspace(lon.min(), lon.max(), 500)

        # Evaluate the spline on the new grid
        spline_pressure = interp_spline(lat_new, lon_new)
        print("Spline interpolation complete.")

        # 4. Visualize the Comparison
        # ============================
        print("Generating comparison plot...")
        fig, axes = plt.subplots(1, 2, figsize=(18, 8), sharey=True)
        fig.suptitle('Surface Pressure Data Comparison (1976)', fontsize=20)

        vmin = values.min()
        vmax = values.max()

        # --- Plot 1: Original Data ---
        ax1 = axes[0]
        ax1.pcolormesh(lon_grid, lat_grid, surface_pressure,
                       shading='auto', cmap='viridis', vmin=vmin, vmax=vmax)
        ax1.set_title('Before Interpolation (Original Data)', fontsize=16)
        ax1.set_xlabel('Longitude', fontsize=12)
        ax1.set_ylabel('Latitude', fontsize=12)
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.set_aspect('equal', adjustable='box')

        # --- Plot 2: Final Map via Cubic Spline ---
        ax2 = axes[1]
        lon_grid_new, lat_grid_new = np.meshgrid(lon_new, lat_new)
        c2 = ax2.pcolormesh(lon_grid_new, lat_grid_new, spline_pressure,
                            shading='auto', cmap='viridis', vmin=vmin, vmax=vmax)
        ax2.set_title('After Cubic Spline Interpolation', fontsize=16)
        ax2.set_xlabel('Longitude', fontsize=12)
        ax2.grid(True, linestyle='--', alpha=0.6)
        ax2.set_aspect('equal', adjustable='box')

        fig.colorbar(c2, ax=axes, shrink=0.75, label='Surface Pressure (Pa)')
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()
        print("Plot displayed.")

    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
    except KeyError as e:
        print(f"Error: A variable was not found in the NetCDF file: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

# --- Main execution ---
if __name__ == '__main__':
    netcdf_file = 'dataset/1976.nc'
    plot_spline_interpolated_map(netcdf_file)
