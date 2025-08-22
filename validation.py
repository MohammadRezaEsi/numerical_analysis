# main.py
# This script performs cross-validation to find the optimal kx and ky
# parameters for RectBivariateSpline interpolation on a NetCDF dataset.

# Required libraries:
# pip install netCDF4 numpy scipy matplotlib scikit-learn

import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata, RectBivariateSpline
from sklearn.model_selection import train_test_split

def find_best_spline_parameters(file_path):
    """
    Performs cross-validation to find the best kx/ky parameters for spline
    interpolation and visualizes the result.

    Args:
        file_path (str): The path to the NetCDF file.
    """
    try:
        # 1. Load and Prepare the Full Dataset
        # =====================================
        print(f"Reading data from '{file_path}'...")
        with nc.Dataset(file_path, 'r') as dataset:
            lat = dataset.variables['latitude'][:]
            lon = dataset.variables['longitude'][:]
            surface_pressure = dataset.variables['sp'][0, :, :]

        if lat[0] > lat[-1]:
            lat = lat[::-1]
            surface_pressure = surface_pressure[::-1, :]
        print("Data successfully extracted.")

        lon_grid, lat_grid = np.meshgrid(lon, lat)
        valid_data_mask = ~np.ma.getmask(surface_pressure)
        
        # Get coordinates and values of all known data points
        all_points = np.vstack((lon_grid[valid_data_mask], lat_grid[valid_data_mask])).T
        all_values = surface_pressure[valid_data_mask]

        # 2. Split Data into Training and Test Sets
        # =========================================
        # We'll use 80% of the data to train the model and 20% to test it.
        points_train, points_test, values_train, values_test = train_test_split(
            all_points, all_values, test_size=0.2, random_state=42
        )
        print(f"Split data into {len(points_train)} training points and {len(points_test)} test points.")

        # 3. Cross-Validation Loop
        # ========================
        results = {}
        k_values = range(1, 6) # Test k values from 1 (linear) to 5

        for kx in k_values:
            for ky in k_values:
                print(f"\nTesting kx={kx}, ky={ky}...")

                # Create a grid with holes where the test data is
                holey_grid = griddata(points_train, values_train, (lon_grid, lat_grid), method='nearest')

                # Create the spline interpolator using the training data
                interp_spline = RectBivariateSpline(lat, lon, holey_grid, kx=kx, ky=ky)

                # Predict values at the test point locations
                # The .ev() method evaluates the spline at specific coordinates
                predictions = interp_spline.ev(points_test[:, 1], points_test[:, 0])

                # Calculate the Root Mean Squared Error (RMSE)
                rmse = np.sqrt(np.mean((predictions - values_test)**2))
                results[(kx, ky)] = rmse
                print(f"  -> RMSE: {rmse:.4f}")

        # 4. Find and Report the Best Parameters
        # ======================================
        best_params = min(results, key=results.get)
        min_rmse = results[best_params]
        print("\n--- Cross-Validation Complete ---")
        print(f"Best parameters found: kx={best_params[0]}, ky={best_params[1]}")
        print(f"Lowest RMSE: {min_rmse:.4f}")

        # 5. Generate Final Map with Best Parameters
        # ==========================================
        print("\nGenerating final map with optimal parameters...")
        # First, fill any original gaps using the nearest method
        filled_pressure = griddata(all_points, all_values, (lon_grid, lat_grid), method='nearest')
        
        # Now, create the final, high-res spline with the best kx/ky
        final_spline = RectBivariateSpline(lat, lon, filled_pressure, kx=best_params[0], ky=best_params[1])
        
        lat_new = np.linspace(lat.min(), lat.max(), 500)
        lon_new = np.linspace(lon.min(), lon.max(), 500)
        spline_pressure = final_spline(lat_new, lon_new)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        lon_grid_new, lat_grid_new = np.meshgrid(lon_new, lat_new)
        c = ax.pcolormesh(lon_grid_new, lat_grid_new, spline_pressure, shading='auto', cmap='viridis')
        fig.colorbar(c, ax=ax, label='Surface Pressure (Pa)')
        ax.set_title(f'Optimal Spline Interpolation (kx={best_params[0]}, ky={best_params[1]})', fontsize=16)
        ax.set_xlabel('Longitude', fontsize=12)
        ax.set_ylabel('Latitude', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.set_aspect('equal', adjustable='box')
        plt.tight_layout()
        plt.show()

    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
    except KeyError as e:
        print(f"Error: A variable was not found in the NetCDF file: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

# --- Main execution ---
if __name__ == '__main__':
    netcdf_file = 'dataset/1976.nc'
    find_best_spline_parameters(netcdf_file)