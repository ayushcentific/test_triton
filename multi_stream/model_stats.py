import pandas as pd
import os
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font

async def _export_final_stats(stats, final = False):
    df = pd.DataFrame.from_dict(stats, orient='index')
    total_cameras = len(df)
    avg_fps = round(df['fps'].mean(), 2)
    avg_cpu = round(df['cpu_usage'].mean(), 2)
    avg_gpu = round(df['gpu_usage'].mean(), 2)

    heading = f"Final Statistics (total camera: {total_cameras}, CPU usage: {avg_cpu}%, GPU usage: {avg_gpu}%, average fps: {avg_fps})"
    df_export = df[['stream_id', 'status', 'base_fps', 'fps', 'frame_count', 'detection_count', 'uptime']]

    # Write to Excel
    output_dir = "model_stats"
    os.makedirs(output_dir, exist_ok=True)
    if final:
        file_path = os.path.join(output_dir, f"final_stats_{total_cameras}_streams.xlsx")
    else:
        file_path = os.path.join(output_dir, f"stats_{total_cameras}_streams.xlsx")
    with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
        df_export.to_excel(writer, index=False, startrow=1)
        
    wb = load_workbook(file_path)
    ws = wb.active
    
    ws.merge_cells('A1:G1')
    cell = ws['A1']
    cell.value = heading
    cell.alignment = Alignment(horizontal='center', vertical='center')
    cell.font = Font(bold=True)

    wb.save(file_path)
    print(f"Exported excel file to: {file_path}")