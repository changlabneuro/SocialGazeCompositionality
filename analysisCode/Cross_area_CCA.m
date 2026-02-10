%% Cross-area CCA
% %% ------------------------------------------------------------------------
% NOTE: Canonical Correlation Analysis (CCA) implementation details
%
% This script implements cross-area population-level CCA using the original
% jPECC framework (Steinmetz et al., 2019–style), with the following design:
%
% 1) Behavioral alignment
%    - Content communication:
%        Trials are aligned across regions by gaze content
%        (face vs. object), while state (high vs. low) is not aligned.
%    - State communication:
%        Trials are aligned across regions by social state
%        (high vs. low), while content (face vs. object) is not aligned.
%    - Alignment is implemented in sortjPECCArray via primitive_type:
%        primitive_type = 0  → state alignment
%        primitive_type = 1  → content alignment
%
% 2) Trial sampling / balancing
%    - For each bootstrap iteration, 50 gaze events per condition are
%      randomly sampled WITH replacement (bootstrap sampling).
%    - Conditions are pooled across long/short durations.
%    - Sampling is performed independently for each brain region.
%
% 3) Temporal structure
%    - Population activity is evaluated across five consecutive epochs:
%        Pre → Fixation → Post
%    - CCA is computed pairwise across epochs internally in jPECC.
%
% 4) Dimensionality reduction
%    - PCA is applied to population activity within jPECC.
%    - Only the first 10 principal components are retained (maxNpc = 10).
%
% 5) Cross-validation
%    - Five-fold cross-validation is used (kfold = 5).
%    - Canonical weights are learned on the training folds.
%    - Test-fold projections are used to compute Pearson correlation
%      between the first pair of canonical variates.
%
% 6) Regularization
%    - L2 regularization is applied in CCA with lambda = 0.5.
%
% 7) Repetition / bootstrapping
%    - The entire procedure is repeated 1000 times (repeat = 1000).
%    - Reported CCA values correspond to the mean across repetitions.
%
% 8) Control analysis
%    - Trial-shuffle control:
%        Trial order is independently shuffled within each region,
%        disrupting cross-region condition alignment while preserving
%        region identity and population structure.
% %% ------------------------------------------------------------------------

clc; clear; close all;

% ---------------- parameters ----------------
kfold        = 5;
lambda       = 0.5;
maxNpc       = 10;
timebins     = 5;
trialSubGrou = 50;
repeat       = 1000;

load('sortArra_mini_block_area.mat')

regions = {'Accg','Bla','Dmpfc','Ofc'};

regionData.Pre = struct( ...
    'Accg', sortArraPreAccg, ...
    'Bla',  sortArraPreBla, ...
    'Dmpfc',sortArraPreDmpfc, ...
    'Ofc',  sortArraPreOfc);

regionData.fixation = struct( ...
    'Accg', sortArraPostAccg, ...
    'Bla',  sortArraPostBla, ...
    'Dmpfc',sortArraPostDmpfc, ...
    'Ofc',  sortArraPostOfc);

regionData.Post = struct( ...
    'Accg', sortArraPostPostAccg, ...
    'Bla',  sortArraPostPostBla, ...
    'Dmpfc',sortArraPostPostDmpfc, ...
    'Ofc',  sortArraPostPostOfc);

regionPairs = nchoosek(1:4,2);   % all region pairs
primitiveTypes = {'state','content'}; % 0 / 1

% ---------------- storage ----------------
results = struct();

for r = 1:repeat
    for p = 1:2
        primitive_flag = p-1;  % 0=state, 1=content

        % ----- build jPECC arrays for all regions -----
        sortArr = struct();
        for i = 1:4
            reg = regions{i};
            sortArr.(reg) = sortjPECCArray( ...
                regionData.Pre.(reg), ...
                regionData.fixation.(reg), ...
                regionData.Post.(reg), ...
                trialSubGrou, timebins, primitive_flag);
        end

        % ----- loop over region pairs -----
        for k = 1:size(regionPairs,1)
            r1 = regions{regionPairs(k,1)};
            r2 = regions{regionPairs(k,2)};
            key = sprintf('%s_%s_%s', r1, r2, primitiveTypes{p});

            % main CCA
            [results.(key).val{r}, results.(key).p{r}] = ...
                jPECC(sortArr.(r1), sortArr.(r2), kfold, lambda);

            % trial-shuffle control
            a = sortArr.(r1)(:, randperm(size(sortArr.(r1),2)));
            b = sortArr.(r2)(:, randperm(size(sortArr.(r2),2)));

            [results.(key).val_shuf{r}, results.(key).p_shuf{r}] = ...
                jPECC(a, b, kfold, lambda);
        end
    end
end
