from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'


def load_raw():
    try:
        return (pd.read_csv(RAW / 'credito_aplicacao_clientes_final.csv', dtype={'cnae_codigo': 'string'}),
                pd.read_csv(RAW / 'credito_comportamental_pedidos_final.csv'))
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise RuntimeError(f'Não foi possível carregar os dados originais: {exc}') from exc
