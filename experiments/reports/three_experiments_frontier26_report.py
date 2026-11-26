"""Integrate only the completed frontier into the original three experiments.

Earlier reports and experiments remain read only. This builder copies the
original non-frontier results and uses the measured 26-slot frontier.
"""
from pathlib import Path
import hashlib
import json
import shutil

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'three_experiments'
FRONTIER=ROOT/'uniform_query_frontier_26'
OUT=ROOT/'three_experiments_frontier26'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one(rows,**conditions):
    found=[row for row in rows if all(row.get(k)==v for k,v in conditions.items())]
    assert len(found)==1,(conditions,len(found))
    return found[0]


def reorder_experiments(tex):
    """Explain noise-aware training before recovery and the query frontier."""
    query_heading=r'\section*{Experiment 2: additional queries under noise}'
    training_heading=r'\section*{Experiment 3: training determines whether extra queries help}'
    conclusion=r'\textbf{Interpretation across the three experiments.}'
    prefix,rest=tex.split(query_heading)
    queries,rest=rest.split(training_heading)
    training,ending=rest.split(conclusion)

    architecture_begin=queries.index(r'\begingroup\small')
    architecture_end=queries.index(r'\par\endgroup',architecture_begin)+len(r'\par\endgroup')
    architecture=queries[architecture_begin:architecture_end].replace(
        'Architecture for the fourth-query comparison and Experiment 3.',
        'Architecture for Experiment 2 and the fourth-query comparison.')
    queries=queries[:architecture_begin]+queries[architecture_end:]
    queries=queries.rstrip()
    assert queries.endswith(r'\newpage')
    queries=queries[:-len(r'\newpage')].rstrip()
    queries=queries.replace(r'\setcounter{section}{2}',r'\setcounter{section}{3}')
    queries=queries.replace(r'\subsection{Fourth-query recovery}',
        'Having established the importance of training with noisy observations,\n'
        'we next ask whether additional interaction can compensate for noise.\n'
        'We first examine fourth-query recovery, then measure the noise--query\n'
        'tradeoff over a wider range of query budgets.\n\n'
        r'\subsection{Fourth-query recovery}')
    queries=queries.replace(r'\label{tab:two}',r'\label{tab:recovery}')
    training=training.replace(r'\label{tab:three}',r'\label{tab:training}')
    prefix=prefix.replace(
        'the learner can find an informative location, whether an additional query\n'
        'helps after a noisy observation, and which training conditions make extra\n'
        'queries useful.',
        'the learner can find an informative location, which training conditions\n'
        'make extra queries useful under noise, and how additional queries\n'
        'compensate for noisy observations.')
    queries=queries.replace(r'\subsection{Noise--query frontiers}',
        '\\begingroup\n\\setlength{\\parskip}{2pt}\n'
        '\\setlength{\\topsep}{3pt}\n\\captionsetup{skip=5pt}\n'
        r'\subsection{Noise--query frontiers}')
    queries=queries.replace(r'\includegraphics[width=0.97\textwidth]{noise_query_frontiers.pdf}',
                            r'\includegraphics[width=0.82\textwidth]{noise_query_frontiers.pdf}')
    ending=(' Fixed observations suffice for simple values. Direct querying\n'
        'avoids difficult value computation when the learner can locate useful\n'
        'information. Simple addresses can be learned without guidance. Under\n'
        'noise, joint training with noisy observations enables extra queries to\n'
        'improve reconstruction and increase noise tolerance.\n\n'
        '\\small\n\\textbf{Provenance.} The simple-value and simple-address controls\n'
        'add 12 runs each. Other results reuse preceding studies. The updated\n'
        'frontier uses 33 newly trained agents and 2,079 model/noise conditions.\n'
        '\\texttt{README.txt} gives reproduction instructions;\n'
        '\\texttt{report\\_data.json} records numerical results.\n'
        '\\par\\endgroup\n\\end{document}\n')
    return (prefix+training_heading.replace('Experiment 3:','Experiment 2:')+'\n\n'
        'The theoretical analysis assumes noiseless observations. We now explore\n'
        'which training conditions make additional queries useful under noise.\n'
        +training.rstrip()+'\n\n'+architecture+'\n\n\\newpage\n'
        +query_heading.replace('Experiment 2:','Experiment 3:')+queries+'\n\n'
        +conclusion+ending)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    original_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in OLD.iterdir() if p.is_file()}
    frontier_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in FRONTIER.iterdir() if p.is_file()}
    config=read(FRONTIER/'config.json')
    audit=read(FRONTIER/'audit.json')
    assert config['budgets']==[3,4,5,6,8,10,12,14,16,20,26]
    assert audit['primary_training_runs']==33 and audit['primary_measurements']==2079
    assert audit['all_training_configs_identical'] and audit['all_seeds_retained']
    for stem in ['address_queries','query_recovery','noise_and_budget']:
        for ext in ['pdf','png']:shutil.copyfile(OLD/f'{stem}.{ext}',OUT/f'{stem}.{ext}')
    for ext in ['pdf','png']:
        shutil.copyfile(FRONTIER/f'noise_frontiers.{ext}',OUT/f'noise_query_frontiers.{ext}')
    for name in ['address_query_curves.json','narrative_values.json']:
        shutil.copyfile(OLD/name,OUT/name)

    frontiers=read(FRONTIER/'frontiers.json')
    summary=read(FRONTIER/'summary.json')
    rows=[]
    for n in [8,14,20,26]:
        cells=[str(n)]
        for eps in [.10,.15,.20,.25]:
            r=one(frontiers,budget=n,seed='mean',error_threshold=eps)
            assert r['status']=='bracketed'
            cells.append(f'{r["noise"]:.4f}')
        rows.append(' & '.join(cells)+r' \\')
    old_tables=(OLD/'result_tables.tex').read_text(encoding='utf-8')
    tables=old_tables.split(r'\newcommand{\FrontierBudgetRows}')[0]
    tables+='\\newcommand{\\FrontierToleranceRows}{\n'+'\n'.join(rows)+'\n}\n\n'
    tables+=r'\newcommand{\ExperimentThreeRows}'+old_tables.split(r'\newcommand{\ExperimentThreeRows}')[1]
    (OUT/'result_tables.tex').write_text(tables,encoding='utf-8')

    old_tex=(OLD/'three_experiments.tex').read_text(encoding='utf-8')
    begin=old_tex.index(r'\section*{Experiment 2 (continued):')
    end=old_tex.index(r'\newpage',begin)
    section=(OUT/'frontier_section.tex').read_text(encoding='utf-8')
    tex=old_tex[:begin]+section.rstrip()+'\n\n'+old_tex[end:]
    tex=tex.replace(r'\textbf{Architecture for Experiments 2 and 3.}',
                    r'\textbf{Architecture for the fourth-query comparison and Experiment 3.}')
    old_provenance='and their held-out test tasks. The frontier adds 816 test conditions\non 24 existing checkpoints, alongside 216 reused conditions.'
    assert old_provenance in tex
    tex=tex.replace(old_provenance,'and their held-out test tasks. The updated frontier uses 33 newly trained\nagents and 2,079 model/noise conditions.')
    # Check the requested edit boundary directly against the original source.
    exp1=r'\section*{Experiment 1:'
    exp2=r'\section*{Experiment 2:'
    exp3=r'\section*{Experiment 3:'
    assert old_tex[old_tex.index(exp1):old_tex.index(exp2)]==tex[tex.index(exp1):tex.index(exp2)]
    assert old_tex[old_tex.index(exp3):old_tex.index(r'\textbf{Provenance.}')]==tex[tex.index(exp3):tex.index(r'\textbf{Provenance.}')]
    old_fourth=old_tex[old_tex.index(exp2):begin]
    new_fourth=tex[tex.index(exp2):tex.index(r'\subsection{Noise--query frontiers}')]
    assert old_fourth.replace(r'\textbf{Architecture for Experiments 2 and 3.}',
        r'\textbf{Architecture for the fourth-query comparison and Experiment 3.}')==new_fourth
    tex=tex.replace(r'\section*{Experiment 2: a fourth query can recover missed information}',
        '\\section*{Experiment 2: additional queries under noise}\n'
        '\\setcounter{section}{2}\n\\setcounter{subsection}{0}\n'
        '\\subsection{Fourth-query recovery}')
    tex=tex.replace(r'\includegraphics[width=\textwidth]{query_recovery.pdf}',
                    r'\includegraphics[width=0.82\textwidth]{query_recovery.pdf}')
    tex=reorder_experiments(tex)
    (OUT/'three_experiments.tex').write_text(tex,encoding='utf-8')

    data=read(OLD/'report_data.json')
    # Frontier entries are replaced; every other numerical entry is retained.
    old_frontier_keys=[k for k in data if 'frontier' in k or 'scaling' in k or 'query_requirements' in k]
    for key in old_frontier_keys:del data[key]
    data['frontier']=dict(source='uniform_query_frontier_26',config=config,
        tolerances=frontiers,mean_errors=summary,
        query_requirements=read(FRONTIER/'query_requirements.json'),
        findings=read(FRONTIER/'findings.json'),pilot_decision=read(FRONTIER/'pilot/decision.json'))
    write(OUT/'report_data.json',data)
    old_data=read(OLD/'report_data.json')
    assert all(data[k]==v for k,v in old_data.items() if k not in old_frontier_keys)
    sources=[OLD/'three_experiments.tex',OLD/'result_tables.tex',OLD/'report_data.json',
        FRONTIER/'config.json',FRONTIER/'summary.json',FRONTIER/'frontiers.json',
        FRONTIER/'findings.json',FRONTIER/'audit.json',FRONTIER/'noise_frontiers.pdf',
        Path(__file__),OUT/'frontier_section.tex',OUT/'README.txt']
    write(OUT/'provenance.json',dict(revision='Noise-aware training is Experiment 2; recovery and the uniform 3--26-query frontier are Experiment 3, with two numbered subsections',
        training_or_evaluation_performed_for_this_edit=False,
        frontier_models=33,frontier_noise_conditions=2079,
        experiment_one_source_unchanged=True,original_experiment_three_results_unchanged=True,
        experiment_order=[1,3,2],
        fourth_query_example_unchanged=True,
        nonfrontier_numerical_entries_unchanged=True,
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        preserved_original_files=original_hashes,preserved_frontier_files=frontier_hashes))
    assert all(sha(ROOT/name)==digest for name,digest in {**original_hashes,**frontier_hashes}.items())
    print(json.dumps(dict(output=str(OUT),original_report_preserved=True,
        experiment_one_unchanged=True,original_experiment_three_results_unchanged=True,
        experiment_order=[1,3,2],fourth_query_example_unchanged=True,
        replaced_old_frontier_data_keys=old_frontier_keys)))


if __name__=='__main__':main()
