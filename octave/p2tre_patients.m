function p2tre_patients(listFile, outFile)
% Per-patient TRE with the official Evaluation.m, unchanged (it must be on the Octave path; Patients = 4).
% listFile: one line per row, tab separated: work folder, row name. Each work folder holds ./Dataset (the official Dataset),
% './Registration Methods/Adagolodjo' (the row's STL folder: Patient1..4/<stem>.stl), ./stlTools and the 5 function files cut from
% Evaluation.m. Evaluation.m runs inside one_run, so its 'clear all' only clears that workspace.
% outFile gets, per row: WHICH lines (where each name resolves), STEMS lines (the frames Evaluation.m reads), PATIENT lines
% (row, patient, TRE in mm as %.17g, IC) and a LAST line (the 50 profile points P of the last patient).
  fid = fopen(listFile, 'r'); L = {};
  while true
    l = fgetl(fid);
    if ~ischar(l), break; end
    if ~isempty(l), L{end+1} = strsplit(l, "\t"); end
  end
  fclose(fid);
  out = fopen(outFile, 'w');
  for n = 1:numel(L)
    w = L{n}{1}; row = L{n}{2};
    cd(w);
    clear -f ICcalc TREcalc SampleProfile ClosetPoint vec_norm
    names = {'ICcalc', 'TREcalc', 'SampleProfile', 'ClosetPoint', 'vec_norm', 'knnsearch', 'jsondecode', 'stlRead', 'absor', 'intriangulation', 'Evaluation'};
    for k = 1:numel(names)
      fprintf(out, 'WHICH\t%s\t%s\t%s\n', w, names{k}, which(names{k}));
    end
    for p = 1:4
      d = dir(['./Dataset', '/Patient', num2str(p), '/LUS Calibration and Pose/', '*.mat']);
      fprintf(out, 'STEMS\t%s\t%d', row, p);
      for i = 1:numel(d)
        fprintf(out, '\t%s', d(i).name(1:end-4));
      end
      fprintf(out, '\n');
    end
    fflush(out);
    r = one_run(w);
    for p = 1:numel(r.TREall)
      fprintf(out, 'PATIENT\t%s\t%d\t%.17g\t%d\n', row, p, r.TREall(p), r.ICall(p));
    end
    fprintf(out, 'LAST\t%s\t%d\t%d', row, numel(r.TREall), size(r.P, 3));
    fprintf(out, '\t%d', r.nT);
    fprintf(out, '\t%.17g', r.P(:));
    fprintf(out, '\n');
    fflush(out);
  end
  fclose(out);
end

function r = one_run(w)
  cd(w);
  Evaluation
  r.TREall = TREall; r.ICall = ICall; r.P = P;
  r.nT = cellfun(@(x) size(x, 1), TumourPoints);
end
