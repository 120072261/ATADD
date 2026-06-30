import csv
import os
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", type=str, required=True,
                        help="Path to logits CSV")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Threshold on real-class prob")
    parser.add_argument("--output_csv", type=str, default=None,
                        help="Output predict.csv path")
    args = parser.parse_args()

    if args.output_csv is None:
        base_path = os.path.dirname(args.input_csv)
        args.output_csv = os.path.join(base_path, "predict.csv")

    n_real, n_fake = 0, 0
    with open(args.input_csv, "r", encoding="utf-8-sig", newline="") as fin, \
         open(args.output_csv, "w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.writer(fout)
        writer.writerow(["name", "predict"])
        for row in reader:
            name = row["name"].strip()
            score = float(row["score"])
            if score >= args.threshold:
                predict = "real"
                n_real += 1
            else:
                predict = "fake"
                n_fake += 1
            writer.writerow([name, predict])

    print(f"Threshold = {args.threshold}")
    print(f"Predicted real: {n_real}")
    print(f"Predicted fake: {n_fake}")
    print(f"Total: {n_real + n_fake}")
    print(f"Done. Saved to {args.output_csv}")


if __name__ == "__main__":
    main()
