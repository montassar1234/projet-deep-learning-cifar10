"""Lance l'API et l'interface React précompilée depuis n'importe quel dossier."""
import argparse
import uvicorn
from src.settings import ROOT

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not (ROOT / "frontend" / "dist" / "index.html").exists():
        raise SystemExit("Interface absente : exécutez npm ci puis npm run build dans frontend/.")
    print(f"Application : http://127.0.0.1:{args.port} | Swagger : /docs")
    uvicorn.run("api.main:app", host="127.0.0.1", port=args.port)
