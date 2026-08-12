import os
import time
import traceback
from functools import reduce
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Generator, Iterable, Iterator, List, Optional, Tuple, Dict, Any

# Import here for enumeration and configuration discovery in the parent process
import predict_res
import predict_com
import pandas as pd


def _compute_model_dir(mod, subfolder: str, model_type: str = "NN") -> str:
    root = os.path.dirname(mod.output_path)
    return os.path.join(root, 'saved_models', subfolder, model_type)


def _run_single(script: str,
                group: str,
                building_type: str,
                climate_model_folder: str) -> Dict[str, Any]:
    """
    Worker executed in a child process. It runs one (script, group, building_type, climate_model_folder)
    unit of work and writes outputs to disk, mirroring the logic in the original scripts.

    Returns a small dict describing the outcome.
    """
    started = time.time()
    try:
        if script == 'res':
            import predict_res as mod
            mod.model_geography = 'nhgis_2010_county_gisjoin'
            mod.model_dir = _compute_model_dir(mod, 'res', 'NN')
            sub = 'res'
            # Ensure unpickling works for models saved when train_res was run as __main__
            import sys
            import train_res as _tr
            setattr(sys.modules['__main__'], 'HVACRegressionTrainer', _tr.HVACRegressionTrainer)
        elif script == 'com':
            import predict_com as mod
            mod.model_geography = 'nhgis_county_gisjoin'
            mod.model_dir = _compute_model_dir(mod, 'com', 'NN')
            sub = 'com'
            # Ensure unpickling works for models saved when train_com was run as __main__
            import sys
            import train_com as _tc
            setattr(sys.modules['__main__'], 'HVACRegressionTrainer', _tc.HVACRegressionTrainer)
        else:
            raise ValueError(f"Unknown script type: {script}")

        sensitivity_name = climate_model_folder.replace(r'eer_weather_files_', '')
        building_output_dir = os.path.join(mod.output_path, sub, mod.model_geography, building_type, sensitivity_name)
        os.makedirs(building_output_dir, exist_ok=True)

        if mod.is_processed(group, building_output_dir):
            return {
                'status': 'skipped',
                'script': script,
                'group': group,
                'building_type': building_type,
                'sensitivity': sensitivity_name,
                'output': os.path.join(building_output_dir, group + '.csv.gz'),
                'elapsed_s': time.time() - started,
            }

        spatial_slice = mod.spatial_tract_lookup_table[mod.spatial_tract_lookup_table['state_climate_zone'] == group].copy()
        spatial_slice = spatial_slice.sort_values(mod.model_geography)
        spatial_slice['building_type'] = building_type

        result_dfs_list: List[pd.DataFrame] = []
        utility_factors: List[pd.DataFrame] = []

        for _, row in spatial_slice.iterrows():
            result_df, utility_factor = mod.predict_for_county(row, building_type, mod.heat_pump_cop, climate_model_folder)
            if result_df is not None:
                result_dfs_list.append(result_df)
                utility_factors.append(pd.DataFrame(
                    utility_factor,
                    columns=['calculation_type', 'building_type', 'weight', 'profile_type', 'tech', 'temp_c', 'state', 'weather_file_2018', 'county', 'value']
                ))

        if result_dfs_list:
            combined_df = reduce(lambda x, y: x.add(y, fill_value=0), result_dfs_list)
            combined_df['sensitivity'] = sensitivity_name
            save_location = os.path.join(building_output_dir, group + '.csv.gz')
            combined_df.round(1).to_csv(save_location, compression='gzip')

            if utility_factors:
                pd.concat(utility_factors).to_csv(
                    os.path.join(building_output_dir, f'{group}_utility_factors.csv'),
                    index=False
                )

            return {
                'status': 'completed',
                'script': script,
                'group': group,
                'building_type': building_type,
                'sensitivity': sensitivity_name,
                'output': save_location,
                'elapsed_s': time.time() - started,
            }
        else:
            return {
                'status': 'no_data',
                'script': script,
                'group': group,
                'building_type': building_type,
                'sensitivity': sensitivity_name,
                'output': None,
                'elapsed_s': time.time() - started,
            }

    except Exception as e:
        return {
            'status': 'error',
            'script': script,
            'group': group,
            'building_type': building_type,
            'sensitivity': climate_model_folder.replace(r'eer_weather_files_', ''),
            'error': str(e),
            'traceback': traceback.format_exc(),
            'elapsed_s': time.time() - started,
        }


def iter_tasks(which: str = 'both') -> Iterator[Tuple[str, str, str, str]]:
    """
    Lazily enumerate tasks as (script, group, building_type, climate_model_folder).
    which: 'res', 'com', or 'both'.
    """
    if which in ('res', 'both'):
        res_groups = predict_res.spatial_tract_lookup_table['state_climate_zone'].unique()
        for climate_model_folder in predict_res.climate_model_folders:
            for group in res_groups:
                for building_type in predict_res.residential_building_types:
                    yield ('res', group, building_type, climate_model_folder)

    if which in ('com', 'both'):
        com_groups = predict_com.spatial_tract_lookup_table['state_climate_zone'].unique()
        for climate_model_folder in predict_com.climate_model_folders:
            for group in com_groups:
                for building_type in predict_com.commercial_building_types:
                    yield ('com', group, building_type, climate_model_folder)


def run_batches(which: str = 'both', cores: int = os.cpu_count() or 1, max_tasks: Optional[int] = None) -> Iterator[Dict[str, Any]]:
    """
    Generator that schedules and yields results for all tasks using up to `cores` workers.
    If cores == 1, runs serially.
    """
    task_iter = iter_tasks(which)

    # Optional cap for debugging
    if max_tasks is not None:
        def capped_iter(it: Iterator[Tuple[str, str, str, str]], limit: int):
            count = 0
            for item in it:
                if count >= limit:
                    break
                count += 1
                yield item
        task_iter = capped_iter(task_iter, max_tasks)

    if cores <= 1:
        for script, group, building_type, cmf in task_iter:
            yield _run_single(script, group, building_type, cmf)
        return

    with ProcessPoolExecutor(max_workers=cores) as ex:
        # Bounded submission using lazy generator consumption
        pending = set()

        # Preload up to cores tasks
        try:
            for _ in range(cores):
                script, group, building_type, cmf = next(task_iter)  # may raise StopIteration
                fut = ex.submit(_run_single, script, group, building_type, cmf)
                pending.add(fut)
        except StopIteration:
            pass

        while pending:
            done_list = []
            for fut in as_completed(pending, timeout=None):
                done_list.append(fut)
                try:
                    result = fut.result()
                except Exception as e:
                    result = {'status': 'error', 'error': str(e), 'traceback': traceback.format_exc()}
                yield result

                # Submit one more task per completed future (keeps up to `cores` in flight)
                try:
                    script, group, building_type, cmf = next(task_iter)
                    new_fut = ex.submit(_run_single, script, group, building_type, cmf)
                    pending.add(new_fut)
                except StopIteration:
                    pass

            for fut in done_list:
                pending.discard(fut)


def _cli():
    import argparse
    parser = argparse.ArgumentParser(description='Batch dispatcher for predict_res and predict_com')
    parser.add_argument('--which', choices=['res', 'com', 'both'], default='both', help='Which scripts to run')
    parser.add_argument('--cores', type=int, default=os.cpu_count() or 1, help='Number of parallel workers (cores)')
    parser.add_argument('--max-tasks', type=int, default=None, help='Optional cap on number of tasks for debugging')
    args = parser.parse_args()

    started = time.time()
    print(f"Starting batch run: which={args.which}, cores={args.cores}, max_tasks={args.max_tasks}")
    completed = skipped = errors = 0

    for event in run_batches(which=args.which, cores=args.cores, max_tasks=args.max_tasks):
        status = event.get('status')
        script = event.get('script')
        group = event.get('group')
        bldg = event.get('building_type')
        sens = event.get('sensitivity')
        outp = event.get('output')

        if status == 'completed':
            completed += 1
            print(f"[OK] {script} | {bldg} | {group} | {sens} -> {outp} ({event.get('elapsed_s', 0):.1f}s)")
        elif status == 'skipped':
            skipped += 1
            print(f"[SKIP] {script} | {bldg} | {group} | {sens} (already processed)")
        elif status == 'no_data':
            print(f"[NO DATA] {script} | {bldg} | {group} | {sens}")
        else:
            errors += 1
            print(f"[ERROR] {script} | {bldg} | {group} | {sens} -> {event.get('error')}\n{event.get('traceback')}")

    print(f"Finished in {time.time() - started:.1f}s. Completed={completed}, Skipped={skipped}, Errors={errors}")


if __name__ == '__main__':
    _cli()
