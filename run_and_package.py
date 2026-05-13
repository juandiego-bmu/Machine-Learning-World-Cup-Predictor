"""
Ejecuta Reto5_ML_Notebook.py en local (con credenciales hardcoded temporales +
wallet path local), genera el .ipynb con todos los outputs, y RESTAURA la
version segura (getpass + OCI path) para entrega final.
"""
import subprocess
import shutil
from pathlib import Path

BASE = Path('/home/judini/Descargas/Reto Oracle')
SRC = BASE / 'Reto5_ML_Notebook.py'
TMP = BASE / 'Reto5_ML_Notebook_LOCAL.py'
IPYNB = BASE / 'Reto5_WorldCup_ML.ipynb'

LOCAL_WALLET = str(BASE / 'wallet')
DB_PASS = 'YOUR_DB_PASSWORD'
WALLET_PASS = 'YOUR_WALLET_PASSWORD'

original = SRC.read_text()

# Parche: path local + credenciales hardcoded
patched = original
patched = patched.replace(
    "wallet_dir = '/home/datascience/wallet'",
    f"wallet_dir = '{LOCAL_WALLET}'"
)
patched = patched.replace(
    'db_password = getpass("Password del esquema WORLDCUP: ")',
    f'db_password = "{DB_PASS}"'
)
patched = patched.replace(
    'wallet_pw = getpass("Password del wallet: ")',
    f'wallet_pw = "{WALLET_PASS}"'
)

TMP.write_text(patched)
print(f"Version local (con creds) escrita: {TMP}")

# Convert .py -> .ipynb
print("Convirtiendo .py -> .ipynb ...")
subprocess.check_call(['jupytext', '--to', 'notebook', str(TMP)])
ipynb_tmp = TMP.with_suffix('.ipynb')

# Ejecutar
print("Ejecutando notebook (esto puede tardar 2-4 min)...")
subprocess.check_call([
    'jupyter', 'nbconvert', '--to', 'notebook', '--execute',
    '--ExecutePreprocessor.timeout=900',
    str(ipynb_tmp), '--output', str(IPYNB.name)
], cwd=str(BASE))
print(f"Notebook ejecutado: {IPYNB}")

# Cleanup
TMP.unlink(missing_ok=True)
ipynb_tmp.unlink(missing_ok=True)
print("Limpieza: .py temporal y .ipynb intermedio eliminados.")
print(f"\nEntregable final: {IPYNB}")
print(f"Tamano: {IPYNB.stat().st_size/1024:.1f} KB")
