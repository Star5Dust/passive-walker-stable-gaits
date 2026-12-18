from pathlib import Path
import subprocess,sys
for script in [f'fig{i}' for i in (1,2,3,4,5,6)]+['check_style']:
 subprocess.run([sys.executable,'-B',str(Path(__file__).with_name(script+'.py'))],check=True)