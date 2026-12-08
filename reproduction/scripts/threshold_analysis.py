"""
threshold_analysis.py
~~~~~~~~~~~~~~~~~~~~~
Responde as duas perguntas do professor usando SÓ arquivos que já existem
(nenhum retreino necessário):

  (A) Varredura de threshold: ao baixar/subir o T_MAD, quantos casos de drift
      a mais você captura e quantos alarmes falsos extras isso custa?

  (B) Casos perdidos: quais amostras de drift passam despercebidas no threshold
      padrão, e o que elas têm em comum (de qual família conhecida elas ficam
      mais próximas no espaço latente)?

Lê: reports/<dataset>/intermediate/mlp_combined_classify_detect_results_m<margin>_lambda<lambda>.csv
Colunas: sample_idx,real_label,pred_label,closest_label,is_drift,pred_prob,min_distance,min_anomaly_score

Uso (na raiz do repo CADE):
    python threshold_analysis.py drebin
    python threshold_analysis.py IDS
    python threshold_analysis.py drebin --baseline 3.5 --csv saida.csv
"""
import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np

IDS_NAMES = {1: 'SSH', 2: 'Hulk', 3: 'Infilteration'}
DREBIN_NAMES = {0: 'FakeInstaller', 1: 'DroidKungFu', 2: 'Plankton', 3: 'GingerMaster',
                4: 'BaseBridge', 5: 'Iconosys', 6: 'Kmin', 7: 'FakeDoc'}

DEFAULT_THRESHOLDS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0]


def fmt(x):
    return f'{x:g}' if x != int(x) else f'{int(x)}.0'


def load_family(path):
    """Retorna lista de (real_label, closest_label, min_dis, min_score)."""
    rows = []
    with open(path) as f:
        next(f)  # cabecalho
        for line in f:
            parts = line.strip().split(',')
            if len(parts) != 8:
                continue
            _, real, _, closest, _, _, min_dis, min_score = parts
            rows.append((int(real), int(closest), float(min_dis), float(min_score)))
    return rows


def metrics_at(rows, newfam, T):
    """TP/FP/FN e metricas com a regra: flagrada se min_score > T."""
    TP = FP = FN = 0
    for real, _, _, score in rows:
        flagged = score > T
        is_drift = (real == newfam)
        if flagged and is_drift:
            TP += 1
        elif flagged and not is_drift:
            FP += 1
        elif (not flagged) and is_drift:
            FN += 1
    prec = TP / (TP + FP) if (TP + FP) else 0.0
    rec = TP / (TP + FN) if (TP + FN) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return TP, FP, FN, prec, rec, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=['drebin', 'IDS'])
    ap.add_argument('--margin', type=float, default=10.0)
    ap.add_argument('--lambda', dest='lam', type=float, default=0.1)
    ap.add_argument('--baseline', type=float, default=3.5, help='threshold de referencia do paper')
    ap.add_argument('--reports', default='reports')
    ap.add_argument('--classifier', default='mlp')
    ap.add_argument('--thresholds', default=None, help='lista separada por virgula')
    ap.add_argument('--csv', default=None, help='salva a varredura agregada em CSV')
    ap.add_argument('--per-family', action='store_true', help='mostra a varredura familia a familia')
    args = ap.parse_args()

    Ts = ([float(t) for t in args.thresholds.split(',')] if args.thresholds
          else DEFAULT_THRESHOLDS)

    if args.dataset == 'drebin':
        items = [(f'drebin_new_{i}', DREBIN_NAMES[i]) for i in range(8)]
        newfam = 7   # o codigo remapeia toda familia nova para 7
    else:
        items = [(f'IDS_new_{IDS_NAMES[i]}', IDS_NAMES[i]) for i in range(1, 4)]
        newfam = 3

    fname = (f'{args.classifier}_combined_classify_detect_results_'
             f'm{fmt(args.margin)}_lambda{args.lam:g}.csv')

    data = {}
    for ds, label in items:
        path = os.path.join(args.reports, ds, 'intermediate', fname)
        if not os.path.exists(path):
            print(f'[aviso] ausente: {path}')
            continue
        data[label] = load_family(path)

    if not data:
        print('Nenhum relatorio encontrado. Rode o main.py/run_*.sh antes.')
        sys.exit(1)

    # ---------- (A) varredura de threshold, agregada ----------
    print('=' * 78)
    print(f'(A) VARREDURA DE THRESHOLD — {args.dataset}  '
          f'(margin={args.margin}, lambda={args.lam})')
    print(f'    {len(data)} familias agregadas (micro-media: soma de TP/FP/FN)')
    print('=' * 78)
    print(f'{"T_MAD":>7}{"capturados":>12}{"perdidos":>10}{"falso alarme":>14}'
          f'{"precisao":>10}{"recall":>9}{"F1":>8}')
    print('-' * 78)

    agg = {}
    for T in Ts:
        TP = FP = FN = 0
        for label, rows in data.items():
            a, b, c, _, _, _ = metrics_at(rows, newfam, T)
            TP += a; FP += b; FN += c
        prec = TP / (TP + FP) if (TP + FP) else 0.0
        rec = TP / (TP + FN) if (TP + FN) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        agg[T] = (TP, FP, FN, prec, rec, f1)
        mark = '  <-- paper' if abs(T - args.baseline) < 1e-9 else ''
        print(f'{T:>7.1f}{TP:>12}{FN:>10}{FP:>14}{prec*100:>9.1f}%{rec*100:>8.1f}%'
              f'{f1*100:>7.1f}%{mark}')

    # ---------- deltas em relacao ao baseline ----------
    if args.baseline in agg:
        bTP, bFP, bFN, _, _, bF1 = agg[args.baseline]
        print()
        print(f'Custo-beneficio de mudar o threshold (referencia T={args.baseline}):')
        print(f'{"T_MAD":>7}{"drift a mais":>14}{"alarmes a mais":>17}'
              f'{"alarmes por drift extra":>26}')
        print('-' * 78)
        for T in Ts:
            if T == args.baseline:
                continue
            TP, FP, FN, _, _, f1 = agg[T]
            dTP, dFP = TP - bTP, FP - bFP
            ratio = (dFP / dTP) if dTP > 0 else float('nan')
            ratio_s = f'{ratio:.1f}' if dTP > 0 else '-'
            print(f'{T:>7.1f}{dTP:>+14}{dFP:>+17}{ratio_s:>26}')
        print()
        print('Leitura: "alarmes por drift extra" = quantos falsos positivos voce')
        print('aceita para cada amostra de drift adicional capturada. Quanto menor,')
        print('melhor o negocio.')

    # ---------- (A2) por familia ----------
    if args.per_family:
        for label, rows in data.items():
            print()
            print(f'--- {label} ---')
            print(f'{"T_MAD":>7}{"TP":>7}{"FN":>7}{"FP":>8}{"prec":>8}{"rec":>8}{"F1":>8}')
            for T in Ts:
                TP, FP, FN, p, r, f1 = metrics_at(rows, newfam, T)
                print(f'{T:>7.1f}{TP:>7}{FN:>7}{FP:>8}{p*100:>7.1f}%{r*100:>7.1f}%{f1*100:>7.1f}%')

    # ---------- (B) casos perdidos no baseline ----------
    print()
    print('=' * 78)
    print(f'(B) CASOS PERDIDOS no threshold padrao T={args.baseline}')
    print('    (amostras de drift que NAO foram flagradas)')
    print('=' * 78)
    print(f'{"familia":<18}{"drift total":>12}{"perdidos":>10}{"% perdido":>11}'
          f'{"score mediano (perdidos)":>26}')
    print('-' * 78)

    missed_closest = defaultdict(Counter)
    for label, rows in data.items():
        drift = [(c, d, s) for real, c, d, s in rows if real == newfam]
        missed = [(c, d, s) for c, d, s in drift if s <= args.baseline]
        if not drift:
            continue
        med = np.median([s for _, _, s in missed]) if missed else float('nan')
        pct = 100 * len(missed) / len(drift)
        print(f'{label:<18}{len(drift):>12}{len(missed):>10}{pct:>10.1f}%{med:>26.2f}')
        for c, _, _ in missed:
            missed_closest[label][c] += 1

    print()
    print('De qual familia CONHECIDA as amostras perdidas ficam mais proximas:')
    print('(se concentrar numa familia so, essa e a explicacao do erro)')
    print('-' * 78)
    for label, cnt in missed_closest.items():
        if not cnt:
            continue
        total = sum(cnt.values())
        top = ', '.join(f'classe {k}: {v} ({100*v/total:.0f}%)'
                        for k, v in cnt.most_common(3))
        print(f'  {label:<18} {top}')

    # ---------- CSV ----------
    if args.csv:
        with open(args.csv, 'w') as f:
            f.write('threshold,TP,FP,FN,precision,recall,f1\n')
            for T in Ts:
                TP, FP, FN, p, r, f1 = agg[T]
                f.write(f'{T},{TP},{FP},{FN},{p:.6f},{r:.6f},{f1:.6f}\n')
        print(f'\nVarredura salva em {args.csv} (pronta para plotar).')


if __name__ == '__main__':
    main()
