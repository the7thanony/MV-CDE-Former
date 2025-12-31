import pandas as pd

def filter_adni1_cohort(dxsum_file_path):

    print("--- Starting ADNI1 Cohort Selection ---")

    try:
        df = pd.read_csv(dxsum_file_path)
    except FileNotFoundError:
        print(f"Error: The file '{dxsum_file_path}' was not found.")
        return None
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")
        return None

    print("Step 1: Preparing and cleaning the data...")

    df = df[df['PHASE'] == 'ADNI1'].copy()
    print(f"  - Found {df['RID'].nunique()} unique participants in the ADNI1 phase.")

    df['EXAMDATE'] = pd.to_datetime(df['EXAMDATE'])
    df = df.sort_values(by=['RID', 'EXAMDATE'])
    df.dropna(subset=['DIAGNOSIS', 'VISCODE2'], inplace=True)
    df['DIAGNOSIS'] = df['DIAGNOSIS'].astype(int)

    print("\nStep 2: Applying Inclusion Criteria...")
    baseline_df = df[df['VISCODE2'] == 'bl']
    included_rids_bl = set(baseline_df[baseline_df['DIAGNOSIS'].isin([1, 2])]['RID'])
    df = df[df['RID'].isin(included_rids_bl)]
    print(f"  - Kept {len(included_rids_bl)} participants with CN or MCI at baseline.")

    visit_counts = df.groupby('RID').size()
    rids_with_followup = set(visit_counts[visit_counts > 1].index)
    df = df[df['RID'].isin(rids_with_followup)]
    print(f"  - Kept {len(rids_with_followup)} participants who have at least one follow-up visit.")

    print("\nStep 3: Applying Exclusion Criteria...")
    current_rids = set(df['RID'].unique())
    rids_to_exclude = set()
    baseline_df_filtered = df[df['VISCODE2'] == 'bl'][['RID', 'DIAGNOSIS']].set_index('RID')

    cn_baseline_rids = baseline_df_filtered[baseline_df_filtered['DIAGNOSIS'] == 1].index
    for rid in cn_baseline_rids:
        if 3 in df[df['RID'] == rid]['DIAGNOSIS'].values:
            rids_to_exclude.add(rid)
    print(f"  - Identified {len(rids_to_exclude)} CN-baseline participants who converted to AD.")

    initial_exclusions = len(rids_to_exclude)
    for rid in cn_baseline_rids:
        if rid in rids_to_exclude: continue
        diag_list = df[df['RID'] == rid]['DIAGNOSIS'].tolist()
        try:
            first_mci_index = diag_list.index(2)
            if 1 in diag_list[first_mci_index + 1:]:
                rids_to_exclude.add(rid)
        except ValueError:
            continue
    print(f"  - Identified {len(rids_to_exclude) - initial_exclusions} CN-baseline participants who reverted from MCI.")

    initial_exclusions = len(rids_to_exclude)
    mci_baseline_rids = baseline_df_filtered[baseline_df_filtered['DIAGNOSIS'] == 2].index
    for rid in mci_baseline_rids:
        if 1 in df[(df['RID'] == rid) & (df['VISCODE2'] != 'bl')]['DIAGNOSIS'].values:
            rids_to_exclude.add(rid)
    print(f"  - Identified {len(rids_to_exclude) - initial_exclusions} MCI-baseline participants who reverted to CN.")

    print("\nStep 4: Finalizing the cohort...")
    final_rids = current_rids - rids_to_exclude
    final_df = df[df['RID'].isin(final_rids)]
    print(f"  - Total participants excluded: {len(rids_to_exclude)}")
    print(f"  - Final ADNI1 cohort size: {len(final_rids)} participants")
    print("\n--- Cohort Selection Complete ---")

    return final_df

if __name__ == "__main__":
    input_filename = "DXSUM_18Aug2025.csv"
    final_cohort_df = filter_adni1_cohort(input_filename)
    
    if final_cohort_df is not None:
        output_filename = "adni1_cohort.csv"
        final_cohort_df.to_csv(output_filename, index=False)
        print(f"\n✅ Success! The final ADNI1 cohort data has been saved to '{output_filename}'.")