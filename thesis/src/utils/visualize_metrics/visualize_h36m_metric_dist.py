import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


# ---------------------------------------------------------
# COMBINED COMPARISON PLOTS
# ---------------------------------------------------------
def prepare_combined_dataframe(gt_data, gen_data):
    """
    Merges ground-truth and generated data dicts into one dataframe.
    Iterates over the union of classes so classes with only GT or only Gen data
    are still included in the visualization.
    """
    records = []
    
    # Build union of all severity classes across GT and Gen
    all_classes = set(gt_data.keys()) | set(gen_data.keys())
    all_classes.discard("overall")
    sorted_classes = sorted(list(all_classes), key=lambda x: int(x) if str(x).isdigit() else str(x))
    keys = ["overall"] + sorted_classes

    for cls_key in keys:
        gt_dict = gt_data.get(cls_key, {})
        gen_dict = gen_data.get(cls_key, {})

        n_seq_gt = len(gt_dict.get("sequence_length", []))
        n_seq_gen = len(gen_dict.get("sequence_length", []))

        # Skip if neither source contains sequences for this class
        if n_seq_gt == 0 and n_seq_gen == 0:
            continue

        cls_name = "Overall" if cls_key == "overall" else f"Class {cls_key}"
        label = f"{cls_name}\n({n_seq_gt} / {n_seq_gen})"

        # Ground truth records
        if n_seq_gt > 0:
            for i in range(n_seq_gt):
                rec = {"Class_Label": label, "Class_ID": cls_key, "Source": "Ground Truth"}
                for k, v in gt_dict.items():
                    if i < len(v):
                        rec[k] = v[i]
                records.append(rec)

        # Generated records
        if n_seq_gen > 0:
            for i in range(n_seq_gen):
                rec = {"Class_Label": label, "Class_ID": cls_key, "Source": "Generated"}
                for k, v in gen_dict.items():
                    if i < len(v):
                        rec[k] = v[i]
                records.append(rec)

    return pd.DataFrame(records)


def plot_pd_feature_comparison_plots(df, distances_df, output_dir):
    """Plots individual paired distributions for GT vs Gen data."""
    features = [
        {
            "key": "mean_step_length", 
            "title": "Mean Step Length", 
            "ylabel": "Length (m)",
            "clinical_note": "Lower = Shorter Strides / Hypokinesia"
        },
        {
            "key": "max_ankle_clearance", 
            "title": "Max Ankle Clearance", 
            "ylabel": "Clearance (m)",
            "clinical_note": "Peak Foot Lift in Swing Phase (Lower = Shuffling)"
        },
        {
            "key": "mean_active_walking_speed", 
            "title": "Mean Active Walking Speed", 
            "ylabel": "Speed (m/s)",
            "clinical_note": "Locomotion Speed During Active Strides (Excludes Pauses)"
        },
        {
            "key": "mean_global_walking_speed", 
            "title": "Mean Global Walking Speed", 
            "ylabel": "Speed (m/s)",
            "clinical_note": "Full Sequence Path Speed (Includes Hesitations/Freezing)"
        },
        {
            "key": "mean_cadence", 
            "title": "Mean Cadence", 
            "ylabel": "Steps / Min",
            "clinical_note": "Step Frequency"
        },
        {
            "key": "mean_emos", 
            "title": "Mean Estimated Margin of Stability (eMoS)", 
            "ylabel": "eMoS (m)",
            "clinical_note": "Mediolateral Dynamic Stability Margin (Lower = Less Stable)"
        }
    ]

    labels = df["Class_Label"].unique()

    for feat_info in features:
        fig, ax = plt.subplots(figsize=(8.5, 6))
        key = feat_info["key"]
        
        sns.boxplot(
            data=df, x="Class_Label", y=key, hue="Source", 
            ax=ax, order=labels,
            palette={"Ground Truth": "cornflowerblue", "Generated": "salmon"},
            showfliers=False
        )

        ax.set_title(
            f"{feat_info['title']}\n[{feat_info['clinical_note']}]", 
            fontsize=13, fontweight='bold', pad=25
        )
        ax.set_ylabel(feat_info["ylabel"])
        ax.set_xlabel("Severity Class\n(Sample sizes: GT / Generated)", fontsize=11)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        
        y_max = df[key].max()
        y_min = df[key].min()
        y_range = max(y_max - y_min, 1e-5)
        ax.set_ylim(y_min - (y_range * 0.05), y_max + (y_range * 0.35))

        x_ticks = [l.get_text() for l in ax.get_xticklabels()]
        for x_idx, label_text in enumerate(x_ticks):
            sev_name = label_text.split('\n')[0]
            
            match = distances_df[(distances_df['Severity'] == sev_name) & (distances_df['Metric'] == key)]
            if not match.empty:
                ks = match.iloc[0]['KS_Stat']
                w = match.iloc[0]['Wasserstein']
                
                # Format with N/A when one of the distributions has 0 sequences
                if not np.isnan(ks) and not np.isnan(w):
                    badge_text = f"K: {ks:.2f}\nW: {w:.2f}"
                else:
                    badge_text = "K: N/A\nW: N/A"
                
                ax.text(
                    x_idx, y_max + (y_range * 0.15), badge_text,
                    ha='center', va='bottom', fontsize=10, fontweight='bold',
                    bbox=dict(facecolor='#f0f2f5', edgecolor='#777777', boxstyle='round,pad=0.3', alpha=0.9)
                )

        ax.legend(
            title="Data Source", 
            bbox_to_anchor=(1.02, 1.0), 
            loc='upper left', 
            borderaxespad=0
        )

        plt.tight_layout()
        out_filename = output_dir / f"h36m_{key}_comparison.png"
        plt.savefig(out_filename, dpi=300, bbox_inches='tight')
        plt.close()