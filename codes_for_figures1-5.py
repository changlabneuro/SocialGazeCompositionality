#%% import libs
import copy
import os
import matplotlib.pyplot as plt    
import numpy as np
import pandas as pd
import seaborn as sns
import pickle as pkl
import matplotlib.colors as mcolors
import matplotlib.collections as mcoll
import matplotlib.cm as cm
#%% --------- figure 1 ---------
#%% import figure 1C1 data
data1C1 = pkl.load(open('figure_1C1_data.pkl', 'rb'))["data1C1"]
#%% plot figure 1C1
for k in range(len(data1C1)):
    bars_soci = data1C1[k]['bars_social']
    bars_non_soci = data1C1[k]['bars_non_social']
    # =========================
    # plotting
    # =========================
    with plt.style.context(
        'style_paper.mplstyle'
    ):
        fig, ax = plt.subplots(
            ncols=1, nrows=1, figsize=[7.25/2.5, 7.25/8]
        )

        colors = ['#E97F26', '#6BBA44']

        for start, end in bars_soci:
            ax.barh(
                1,
                width=(end - start + 1) / 100,
                left=start / 100,
                height=1,
                color=colors[0]
            )

        for start, end in bars_non_soci:
            ax.barh(
                0,
                width=(end - start + 1) / 100,
                left=start / 100,
                height=-1,
                color=colors[1]
            )

        ax.set_xlabel('Time (s)')
        ax.set_yticks([1, 0])
        ax.set_yticklabels(['Face', 'Object'])

        fileName = (
            f'fig1C1_{k}_'
            '.pdf'
        )
        # plt.savefig(fileName, dpi=600)
    plt.show()
#%% import figure 1C2 data
data1C2 = pkl.load(open('figure_1C2_data.pkl', 'rb'))
sociFracMartMiniBlocResh = data1C2['sociFracMartMiniBlocResh']
sociFracMartMiniBlocGroupResh = data1C2['sociFracMartMiniBlocGroupResh']
#%% plot figure 1C2
inpuData = copy.deepcopy(sociFracMartMiniBlocResh)
with plt.style.context('style_paper.mplstyle'):
    # sns.set(style = "ticks")
    f, ax1 = plt.subplots(ncols=1, nrows=1, sharey=True,figsize=[3.54/1.5,3.54/2])
    g1 = sns.heatmap(
                        inpuData,
                        yticklabels = [i for i in range(1,inpuData.shape[0]+1)],
                     cmap = 'viridis',
                     # square = True,
                      # linewidths=0.2,
                     ax = ax1)
    ax1.set_yticks([1,11,21,31,41],[1,11,21,31,41])
    ax1.set_xticks([1.5,4.5,7.5,10.5,13.5,16.5,19.5,22.5],[1,2,3,4,5,6,7,8])
    plt.xlabel('Run')
    plt.ylabel('Session')

    plt.tight_layout()
    fileName = 'fig1C2_1_blocLabelMatr.pdf'
    # plt.savefig(fileName,dpi = 600)
plt.show()

inpuData = copy.deepcopy(sociFracMartMiniBlocGroupResh)
with plt.style.context('style_paper.mplstyle'):
    # sns.set(style = "ticks")
    f, ax1 = plt.subplots(ncols=1, nrows=1, sharey=True,figsize=[3.54/1.5,3.54/2])
    g1 = sns.heatmap(
                        inpuData,
                        yticklabels = [i for i in range(1,inpuData.shape[0]+1)],

                     cmap = 'viridis',
                     # square = True,
                      # linewidths=0.2,
                     ax = ax1)
    ax1.set_yticks([1,11,21,31,41],[1,11,21,31,41])
    ax1.set_xticks([1.5,4.5,7.5,10.5,13.5,16.5,19.5,22.5],[1,2,3,4,5,6,7,8])
    plt.xlabel('Run')
    plt.ylabel('Session')
    plt.tight_layout()
    fileName = 'fig1C2_2_blocLabelMatr_Group.pdf'
    # plt.savefig(fileName,dpi = 600)
plt.show()
#%% import figure 1D data
coefs_pub_sorted = pkl.load(open('figure_1D_data.pkl', 'rb'))["coefs_pub_sorted"]
#%% plot figure 1D
with plt.style.context('style_paper.mplstyle'):
    fig, ax = plt.subplots(figsize=(5, 2))
    ax.errorbar(
        coefs_pub_sorted["Estimate (log-odds)"],
        coefs_pub_sorted["Predictor"],
        xerr=[
            coefs_pub_sorted["Estimate (log-odds)"] - coefs_pub_sorted["95% CI (Lower)"],
            coefs_pub_sorted["95% CI (Upper)"] - coefs_pub_sorted["Estimate (log-odds)"]
        ],
        fmt='.',
        color='#1f77b4',  # consistent scientific blue
        ecolor='gray',
        capsize=0
    )
    ax.axvline(0, color='black', linestyle='--', linewidth=0.8)
    ax.set_xlabel("Estimate (log odds)", fontsize=9)
    ax.set_ylabel("Predictor",)
    ax.tick_params(axis='both')
    plt.tight_layout()
    fileName = 'fig1D_GLMM_Fixed_Effects.pdf'
    # plt.savefig(fileName,dpi = 600)
plt.show()
#%% import figure 1E data
figure_1E_data = pkl.load(open('figure_1E_data.pkl', 'rb'))["figure_1E_data"]
plot_state_df = figure_1E_data['plot_state_df']
plot_content_df = figure_1E_data['plot_content_df']
plot_duration_df = figure_1E_data['plot_duration_df']
plot_state_content_df = figure_1E_data['plot_state_content_df']
plot_content_duration_df = figure_1E_data['plot_content_duration_df']
#%% plot figure 1E_1: Predicted Probability for M1_content (Object vs. Face)
with plt.style.context('style_paper.mplstyle'):

    fig, ax = plt.subplots(figsize=(1.75, 2))
    ax.bar(plot_content_df['M1_content'], plot_content_df['prob'],
           yerr=[plot_content_df['prob'] - plot_content_df['asymp.LCL'],
                 plot_content_df['asymp.UCL'] - plot_content_df['prob']],
           # capsize=0, color=['lightgray', 'skyblue'], edgecolor='black')
           capsize=0, color=['#6BBA44', '#E97F26'], edgecolor='black')
    
    # ax.set_title("Predicted Probability of M2 Social Gaze\nby M1 Content", fontsize=14)
    ax.set_title("Main effect: M1 content", fontsize=10)
    ax.set_ylabel("Predicted probability\n of M2 social gaze")
    ax.set_xlabel("M1 content")
    ax.set_ylim(0, 0.3)
    # plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    fileName = 'fig1E_2_Predicted_Probability_of_M2_Social_Gaze_by_M1_Content.pdf'
    # plt.savefig(fileName,dpi = 600)
plt.show()
#%% plot figure 1E_2: Predicted Probability for M1_state (Low vs. High)
with plt.style.context('style_paper.mplstyle'):

    fig, ax = plt.subplots(figsize=(1.75, 2))
    ax.bar(plot_state_df['M1_state'], plot_state_df['prob'],
           yerr=[plot_state_df['prob'] - plot_state_df['asymp.LCL'],
                 plot_state_df['asymp.UCL'] - plot_state_df['prob']],
           capsize=0, color=['lightgray', 'orchid'], edgecolor='black')
    
    ax.set_title("Main effect: M1 state", fontsize=10)
    ax.set_ylabel("Predicted probability\n of M2 social gaze")
    ax.set_xlabel("M1 state")
    ax.set_ylim(0, 0.3)
    # plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    fileName = 'fig1E_2_Predicted_Probability_of_M2_Social_Gaze_by_M1_State.pdf'
    # plt.savefig(fileName,dpi = 600)
plt.show()
#%% plot figure 1E_3: Predicted Probability for M1_duration (Short vs. Long)
with plt.style.context('style_paper.mplstyle'):

    fig, ax = plt.subplots(figsize=(1.75, 2))
    ax.bar(plot_duration_df['M1_duration'], plot_duration_df['prob'],
           yerr=[plot_duration_df['prob'] - plot_duration_df['asymp.LCL'],
                 plot_duration_df['asymp.UCL'] - plot_duration_df['prob']],
           capsize=0, color=['lightgray', 'lightgreen'], edgecolor='black')
    
    ax.set_ylabel("Predicted probability\n of M2 social gaze")
    ax.set_title("Main effect: M1 duration")

    # ax.set_ylabel("Predicted Probability")
    ax.set_xlabel("M1 duration")
    ax.set_ylim(0, 0.3)
    # plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    fileName = 'fig1E_3_Predicted_Probability_of_M2_Social_Gaze_by_M1_Duration.pdf'
    # plt.savefig(fileName,dpi = 600)
plt.show()
#%% plot figure 1E_4: Predicted Probability by M1_state × M1_content interaction (bar plot with color grouping)
with plt.style.context('style_paper.mplstyle'):
    fig, ax = plt.subplots(figsize=(3, 2))
    # Bar plot with dodge
    group_labels = plot_state_content_df['M1_state']
    x = np.arange(len(group_labels.unique()))
    width = 0.35
    
    # Plot bars
    for i, content in enumerate(['Object', 'Face']):
        data = plot_state_content_df[plot_state_content_df['M1_content'] == content]
        ax.bar(x + (i - 0.5) * width, data['prob'], width=width,
               yerr=[data['prob'] - data['asymp.LCL'], data['asymp.UCL'] - data['prob']],
               label=f"{content}", capsize=0,
               color=['#6BBA44', '#E97F26'][i], edgecolor='black')
    
    # Customize plot
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels.unique())
    ax.set_ylabel("Predicted probability\n of M2 social gaze")
    ax.set_xlabel("M1 state")
    ax.set_title("Interaction: M1 state × M1 content")
    ax.set_ylim(0, 0.3)
    ax.legend(loc = 2)
    plt.tight_layout()
    # ax.grid(axis='y', linestyle='--', alpha=0.7)
    fileName = 'fig1E_4_Predicted_Probability_of_M2_Social_Gaze_by_Interaction_M1_State_M1_Content.pdf'
    # plt.savefig(fileName,dpi = 600)
plt.show()
#%% plot figure 1E_5: Predicted Probability by M1_content × M1_duration interaction (bar plot with color grouping)
with plt.style.context('style_paper.mplstyle'):
    fig, ax = plt.subplots(figsize=(3, 2))
    group_labels = plot_content_duration_df['M1_duration']
    x = np.arange(len(group_labels.unique()))
    width = 0.35
    # Plot bars
    for i, content in enumerate(['Object', 'Face']):
        data = plot_content_duration_df[plot_content_duration_df['M1_content'] == content]
        ax.bar(x + (i - 0.5) * width, data['prob'], width=width,
               yerr=[data['prob'] - data['asymp.LCL'], data['asymp.UCL'] - data['prob']],
               label=f"{content}", capsize=0,
               color=['#6BBA44', '#E97F26'][i], edgecolor='black')
    
    # Customize plot
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels.unique())
    ax.set_ylabel("Predicted probability\n of M2 social gaze")
    ax.set_xlabel("M1 duration")
    ax.set_title("Interaction: M1 content × M1 duration")
    ax.set_ylim(0, 0.3)
    ax.legend()
    # ax.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()      
    fileName = 'fig1E_5_Predicted_Probability_of_M2_Social_Gaze_by_Interaction_M1_Content_M1_Duration.pdf'
    # plt.savefig(fileName,dpi = 600)
plt.show()
#%% --------- figure 2 ---------
#%% import figure 2A data
data2A = pkl.load(open('figure_2A_data.pkl', 'rb'))
stateRDM = data2A['stateRDM']
contentRDM = data2A['contentRDM']
durationRDM = data2A['durationRDM'] 
#%% plot model stateRDM, contentRDM, durationRDM
inpuData = copy.deepcopy(durationRDM)
with plt.style.context('style_paper.mplstyle'):
    # sns.set(style = "ticks")
    f, ax1 = plt.subplots(ncols=1, nrows=1, sharey=True,figsize=[3.54/1.5,3.54/2])
    g1 = sns.heatmap(
                        inpuData,
                     # cbar=False,
                     cmap = 'viridis',
                     square = True,
                     linewidths=0.2,
                     
                     ax = ax1)
    ax1.set_yticks([])
    ax1.set_xticks([])
    # ax1.set_yticklabels(['1','0.5','0','-0.5'],rotation = 0)
    # plt.title('')
    plt.tight_layout()
    # fileName = 'fig2A_durationRDM.pdf'
    # plt.savefig(fileName,dpi = 600)
plt.show()
#%% import figure 2C data
data2C = pkl.load(open('figure_2C_data.pkl', 'rb'))
DmpfcRDM = data2C['DmpfcRDM']
AccgRDM = data2C['AccgRDM']
BlaRDM = data2C['BlaRDM']
OfcRDM = data2C['OfcRDM']
#%% plot figure 2C neural RDM
inpuData = copy.deepcopy(OfcRDM)
with plt.style.context('style_paper.mplstyle'):
    # sns.set(style = "ticks")
    f, ax1 = plt.subplots(ncols=1, nrows=1, sharey=True,figsize=[3.54/1.5,3.54/2])
    g1 = sns.heatmap(
                        inpuData,
                     # cbar=False,
                     cmap = 'viridis',
                     square = True,
                     linewidths=0.2,
                     
                     ax = ax1)
    ax1.set_yticks([])
    ax1.set_xticks([])
    # ax1.set_yticklabels(['1','0.5','0','-0.5'],rotation = 0)
    # plt.title('')
    plt.tight_layout()
    # fileName = 'fig2C_OFC_RDM.pdf'
    # plt.savefig(fileName,dpi = 600)
plt.show()
#%% import figure 2D data
data2D = pkl.load(open('figure_2D_data.pkl', 'rb'))
shuffMean = data2D['shuffMean']
shuffStd = data2D['shuffStd']
coffMatr = data2D['coffMatr']
#%% plot
hypoLabes = [ 'Content','State', 'Duration']
areas = ['BLA','ACCg','dmPFC','OFC']
with plt.style.context('style_paper.mplstyle'):
    fig, ax = plt.subplots(figsize=(3.45*2.35,3.54/1.5))
    widt = 0.2
    colors = sns.color_palette()
    i = 0
    # for j in range([0,4)]:
    for j in [1,0,2,3]:
        # i = 0
        plt.bar([1+i*widt,2+i*widt,3+i*widt],coffMatr[j,:,0],width = widt*0.75,label = areas[i],color = colors[j])
        if i==3:
            plt.errorbar([1+i*widt,2+i*widt,3+i*widt],shuffMean[j,:], yerr=shuffStd[j,:]*1,
                         lw = 0.5,
                         color = 'black',
                         linestyle='none',
                         label='Shuffled data ± 1 std',capsize=1)
        else:
            plt.errorbar([1+i*widt,2+i*widt,3+i*widt],shuffMean[j,:], yerr=shuffStd[j,:]*1,
                         lw = 0.5,
                         color = 'black',
                         linestyle='none',
                         capsize=1)  
            
        i+=1                
    plt.xticks([1+1.5*widt,2+1.5*widt,3+1.5*widt],hypoLabes )
    plt.xlabel('Model RDM')
    plt.ylabel('β estimate')
    plt.legend(bbox_to_anchor=(1, 0.8))

    # plt.tight_layout()
    fileName = 'fig2D_betaRDM.pdf'
    # plt.savefig(fileName,dpi = 600)
plt.show()
#%% --------- figure 3 ---------
#%% import figure 3B data
data3B = pkl.load(open('figure_3B_data.pkl','rb'))
crossDecodingMatrixACCg = data3B['crossDecodingMatrixACCg']
crossDecodingMatrixBLA = data3B['crossDecodingMatrixBLA']
crossDecodingMatrixdmPFC = data3B['crossDecodingMatrixdmPFC']
crossDecodingMatrixOFC = data3B['crossDecodingMatrixOFC']   
#%% plot figure 3B
with plt.style.context('style_paper.mplstyle'):
    fig, ax = plt.subplots(figsize=(3.54/1.25, 3.45/2))  # Adjust aspect ratio for horizontal layout
    height = 0.1  # Bar height instead of width
    
    sns.heatmap(crossDecodingMatrixBLA,
                square = True,vmin=0.5, vmax=1,annot=True,fmt=".2f",
                annot_kws={"size": 8},
                cbar_kws={'label': 'Decoding accuracy'})
    plt.xticks([0.5,1.5],['State','Content'])
    plt.yticks([0.5,1.5],['State','Content'])
    plt.xlabel('Testing')
    plt.ylabel('Training')
    plt.title('dmPFC')
    plt.tight_layout()
    fileName = 'fig3B_BLA.pdf'
    # plt.savefig(dataPath2+fileName,dpi = 600)
plt.show()
#%% import figure 3C data
figure_3C_data = pkl.load(open('figure_3C_data.pkl','rb'))
content_state_TDR_ACCg = figure_3C_data['content_state_TDR_ACCg']
content_state_TDR_BLA = figure_3C_data['content_state_TDR_BLA']
content_state_TDR_dmPFC = figure_3C_data['content_state_TDR_dmPFC']
content_state_TDR_OFC = figure_3C_data['content_state_TDR_OFC']
#%% plot figure 3C
inpuData = copy.deepcopy(content_state_TDR_dmPFC) # change here for different areas
angles_perm = inpuData['angles_perm']
observed_angle = inpuData['observed_angle']
X_pca = inpuData['X_pca']
state_proj = inpuData['state_proj']
content_proj = inpuData['content_proj']
pca = inpuData['pca']
condition_names = ['face_high', 'object_high', 'face_low', 'object_low']

with plt.style.context('style_paper.mplstyle'):
    fig, axes = plt.subplots(1, 2, figsize=(4, 2))
    fig.suptitle('dmPFC', fontsize=10)
    plt.subplot(121)
    plt.hist(angles_perm, bins=40, color='gray', alpha=0.7, label='Permuted')
    plt.axvline(observed_angle, color='red', linestyle='--', label=f'Observed: {observed_angle:.2f}°')
    plt.xlabel("Angle (degrees)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.subplot(122)
    colors = ['#ed8800', '#72c23a', '#ed8800', '#72c23a']
    for i, name in enumerate(condition_names):
        if i ==0 or i==1:
            plt.scatter(*X_pca[i, :2], color=colors[i], s=200)
        else:
            plt.plot(
                X_pca[i, 0],
                X_pca[i, 1],
                marker='o',
                markersize=7,           
                markerfacecolor='none',
                markeredgecolor=colors[i],
                markeredgewidth=1,
                linestyle='-.',           
)
        plt.text(*X_pca[i, :2]*1.02, name, fontsize=8, ha='center', va='center')

    plt.quiver(0, 0, state_proj[0], state_proj[1], color='#2077b2', scale=1, angles='xy', scale_units='xy', width=0.01, label='State Axis')
    plt.quiver(0, 0, content_proj[0], content_proj[1], color='#9267bb', scale=1, angles='xy', scale_units='xy', width=0.01, label='Content Axis')

    expl_var = pca.explained_variance_ratio_ * 100
    plt.xlabel(f"PC1 ({expl_var[0]:.1f}%)")
    plt.ylabel(f"PC2 ({expl_var[1]:.1f}%)")
    plt.grid(True)
    plt.axis("equal")
    plt.legend(loc =5)
    plt.tight_layout()
    
    fileName = 'fig3C_content_state_TDR_dmPFC.pdf'
    # plt.savefig(fileName,dpi = 600)
plt.show()
#%% import figure 3D MDS data
figure_3D_MDS_data = pkl.load(open('figure_3D_MDS_data.pkl','rb'))
X_transformed_ACCg = figure_3D_MDS_data['X_transformed_ACCg']
X_transformed_BLA = figure_3D_MDS_data['X_transformed_BLA'] 
X_transformed_dmPFC = figure_3D_MDS_data['X_transformed_dmPFC']
X_transformed_OFC = figure_3D_MDS_data['X_transformed_OFC']
#%%
X_transformed = copy.deepcopy(X_transformed_dmPFC)# change here for different areas
for i in range(3):
    X_transformed[:,i] = (max(X_transformed[:,i]) - X_transformed[:,i])/(max(X_transformed[:,i]) - min(X_transformed[:,i]))

faceObejColors = ['#E97F26', "#6BBA44"]
with plt.style.context('style_paper.mplstyle'):
    fig1=plt.figure(figsize=(3.45/1.2,3.54/1.5))
    ax=fig1.add_subplot(projection='3d')
    
    
    edgeColors = ['#E97F26','#E97F26','#6BBA44','#6BBA44','#E97F26','#E97F26','#6BBA44','#6BBA44']
    faceColors = ['#E97F26','#E97F26','#6BBA44','#6BBA44','none','none','none','none']
    sizeALl = [200,100,200,100,200,100,200,100]
    for i in range(8):
        ax.scatter(X_transformed[i,0],
                   X_transformed[i,1],
                   X_transformed[i,2],
                   facecolors=faceColors[i],
                   edgecolors=edgeColors[i],
                   s=sizeALl[i],
                   linewidths=2)
    ax.scatter([],
               [],
               [],
               facecolors='gray',
               edgecolors='gray',
               s=100,
               label = ''
               )
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    ax.set_xticks([0,0.5,1],[0,0.5,1])
    ax.set_yticks([0,0.5,1],[0,0.5,1])
    ax.set_zticks([0,0.5,1],[0,0.5,1])
    ax.set_xlabel('MDS dim1')
    ax.set_ylabel('MDS dim2')
    ax.set_zlabel('MDS dim3')
    ax.set_title('dmPFC')
    ax.view_init(elev=10., azim=-45, roll=5)# the specific view angle might need to be adjusted for different areas
    fileName = 'fig3D_MDS_dmPFC.pdf'
    # plt.savefig(fileName,dpi = 600)
plt.show()
#%% import figure 3D right_StatContSDGene_data
figure_3D_right_StatContSDGene_data = pkl.load(open('figure_3D_right_StatContSDGene_data.pkl','rb'))
values_coll = figure_3D_right_StatContSDGene_data['values_coll']
mean_shuffle_coll = figure_3D_right_StatContSDGene_data['mean_shuffle_coll']
std_shuffle_coll = figure_3D_right_StatContSDGene_data['std_shuffle_coll'] 
areas = ['ACCg','BLA','dmPFC','OFC']
hypoLabes = ['State','Content']
#%% plot figure 3D right_StatContSDGene
for a in range(4):
    with plt.style.context('style_paper.mplstyle'):
        fig, ax = plt.subplots(figsize=(3.54/1.5, 3.45/2.5))  # Adjust aspect ratio for horizontal layout
        height = 0.1  # Bar height instead of width
        y_positions = [1 + i * height for i in range(3)]
        values = values_coll[a]
        mean_shuffle = mean_shuffle_coll[a]
        std_shuffle = std_shuffle_coll[a]
        # Create horizontal bars
        colors = ['gray','#1f77b4', '#9467bd', 'gray']  # Last two bars are gray
        for i in range(len(values)):
            plt.barh(y_positions[i], values[i], color=colors[i], height=height*0.75, label=areas[0],edgecolor='black')
        # Add error bars
        plt.errorbar(mean_shuffle, y_positions, xerr=std_shuffle, 
                    linestyle='none', color='black', lw=0.1, capsize=0.5, label='Shuffled data ± 1 std')
    
        # Y-axis labels
        plt.yticks(y_positions, [ 'Shattering Dim.', 'State Gen.', 'Content Gen.'])#'State Deco.', 'Content Deco.',
    
        plt.xlim([0, 1])  # Adjust x-axis rangeS
        plt.xlabel('Performance')
        # plt.title(areas[a])
        fileName = 'fig3D_right_StatContSDGene'+areas[a]+'.pdf'
        # plt.savefig(fileName,dpi = 600)
    plt.show()
#%% --------- figure 4 ---------
#%% load data for figure 4B
figure_4B_data = pkl.load(open('figure_4B_data.pkl', 'rb'))
areasUnique = figure_4B_data['areasUnique']
seleCollAllRegionRatio = figure_4B_data['seleCollAllRegionRatio']
#%% plot figure 4B
cat_colors = ['#875DAF',    # Pure content
              '#226BA6',    # Pure state
              '#FDB813',    # Linear mixed  ← kept
              '#808080',    # Non-linear mixed  ← new, high-contrast amber
              'white']    # Remaining neurons

cat_labels = ['Pure content selectivity',
              'Pure state selectivity',
              'Linear mixed selectivity',
              'Nonlinear mixed selectivity',
              'Unclassified']           # 5th slice

region_order = [1, 0, 2, 3]   # BLA, ACCg, dmPFC, OFC
region_names = ['BLA (n=537)', 'ACCg (n=236)',
                'dmPFC (n=187)', 'OFC (n=241)']

with plt.style.context('style_paper.mplstyle'):
    # one long row – wide canvas for 4 pies
    fig, axs = plt.subplots(1, 4, figsize=(3.54*2, 3.54/2))
    
    legend_handles = None
    for ax, r_idx, title in zip(axs, region_order, region_names):
        # columns 1-4 plus LAST column (-1) = remaining neurons
        sizes = seleCollAllRegionRatio[r_idx, [1, 2, 3, 4, -1]]
        
        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=None,
            colors=cat_colors,
            startangle=90,
            autopct='%1.1f%%',
            wedgeprops={'edgecolor': 'gray'},
            textprops={'fontsize': 9}        # larger % text
        )
        ax.set_title(title, fontsize=10)

        if legend_handles is None:
            legend_handles = wedges          # keep handles for shared legend
    
    # shared legend underneath
    fig.legend(legend_handles, cat_labels,
               loc='lower center',
               bbox_to_anchor=(0.5, -0.08),
               ncol=5,
               frameon=False)
    
    plt.tight_layout()
    fileName = 'fractionNeuronTypes_pie_row_5cats_update.pdf'
    # plt.savefig(fileName, dpi=300)
plt.show()
#%% load data for figure 4C
figure_4C_data = pkl.load(open('figure_4C_data.pkl', 'rb'))   
examDataColl = figure_4C_data['examDataColl']
#%% plot figure 4C
neurTypes = ['PureContent','PureState','LinearMix']
for i, neurType in enumerate(neurTypes):
    means = examDataColl[neurType]['means']
    sems = examDataColl[neurType]['sems']    
    x_labels = ['Face', 'Object']
    x = np.arange(len(x_labels))
    bar_width = 0.35
    with plt.style.context('style_paper.mplstyle'):
        f, ax = plt.subplots(ncols=1, nrows=1, sharey=False, sharex=False, figsize=[3.54/2, 3.54/2.5])
        # Colors
        face_color = '#e97f26'
        object_color = '#6bba44'
        
        # face_color = '#808080'
        # object_color = '#808080'
        
        # fig, ax = plt.subplots(figsize=(2.2, 2))
        
        # Plot bars
        for ii, content in enumerate(x_labels):
            high_color = face_color if content == 'Face' else object_color
        
            # High state = filled
            ax.bar(x[ii] - bar_width/1.8,
                    means[content, 'High state'],
                    yerr=sems[content, 'High state'],
                    width=bar_width,
                    color=high_color,
                    edgecolor=high_color,
                    label='High state' if i == 0 else "")
        
            # Low state = empty with matching edge color
            ax.bar(x[ii] + bar_width/1.8,
                    means[content, 'Low state'],
                    yerr=sems[content, 'Low state'],
                    width=bar_width,
                    color='white',
                    ls = '--',
                    edgecolor=high_color,
                    linewidth=1.5,
                    label='Low state' if i == 0 else "")
        
        # Labels and layout
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel('Content')
        ax.set_ylabel("Firing rate\n(normalized)")
        # ax.set_ylim(0, 1)
        ax.legend(frameon=False, loc='best')
        # ax.set_title(f"Neuron {i}")
        fileName = 'fig4C_example_'+neurType+'.pdf'
        plt.tight_layout()
        # plt.savefig(fileName, dpi=300)
        
        # plt.tight_layout()
        plt.show()
#%% load data for figure 4D
figure_4D_data = pkl.load(open('figure_4D_data.pkl', 'rb'))
#%% plot figure 4D`
regions = ['BLA','ACCg',  'dmPFC', 'OFC']
labels = ['linear', 'state', 'content', 'state+content']
def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip('#')
    return np.array([int(hex_color[i:i+2], 16) for i in (0, 2, 4)])
def rgb_to_hex(rgb):
    return '#{:02x}{:02x}{:02x}'.format(*rgb.astype(int))

def mix_colors(hex1, hex2):
    return rgb_to_hex((hex_to_rgb(hex1) + hex_to_rgb(hex2)) / 2)

color_linear = "#fdb813"
color_content = "#865dad"
color_state = "#236ba4"
color_mix = mix_colors(color_content, color_state)

colors = [color_linear, color_state, color_content, color_mix]
path3 = '/Users/qiguangyao/Library/CloudStorage/OneDrive-YaleUniversity/postDocProg/intermediates/code_data/revision_figures/'

with plt.style.context('style_paper.mplstyle'):

    f, ax1 = plt.subplots(ncols=4, nrows=1, sharey=False,sharex = True, figsize=[3.54*2,3.54/1.5])
    for i, region in enumerate(regions):
        data = figure_4D_data[0][region]['means']
        means = figure_4D_data[0][region]['means']
        sems = figure_4D_data[0][region]['sems']
        # means = [np.mean(d) for d in data]
        # sems = [np.std(d)/np.sqrt(len(d)) for d in data]
        
        # save means and sems for later use and statistical testing
        # pkl.dump({'means': means, 'sems': sems}, open(os.path.join(path3, f'{region}_removLinearUpdate_stats.pkl'), 'wb'))
        plt.subplot(1, 4, i+1)
        plt.bar(range(4), means, yerr=sems,color=colors)
        
        plt.title(region)
        if i ==0:
            plt.ylabel('Generalization performance')
            # plt.xticks(range(4), labels, rotation=30)
            plt.xticks(range(4), labels, rotation=30)
            # plt.xlabel("Neuron removal condition (n-matched)")
        plt.ylim(bottom = 0.6)
        
    
    plt.tight_layout()
    fileName = 'fig4D.pdf'
    # plt.savefig(fileName, dpi=300)
        
        # 
plt.show()







# #%%
# figure_4D_data = pkl.load(open('figure_4D_data.pkl', 'rb'))
# decoStatGeneACCgBladmPFCOfc_with_linear = figure_4D_data['decoStatGeneACCgBladmPFCOfc_with_linear']
# decoStatGeneACCgBladmPFCOfc_without_linear = figure_4D_data['decoStatGeneACCgBladmPFCOfc_without_linear']
# decoStatGeneACCgBladmPFCOfcShuffle_with_linear = figure_4D_data['decoStatGeneACCgBladmPFCOfcShuffle_with_linear']
# decoStatGeneACCgBladmPFCOfcShuffle_without_linear = figure_4D_data['decoStatGeneACCgBladmPFCOfcShuffle_without_linear']
# decoContGeneACCgBladmPFCOfc_with_linear = figure_4D_data['decoContGeneACCgBladmPFCOfc_with_linear']
# decoContGeneACCgBladmPFCOfc_without_linear = figure_4D_data['decoContGeneACCgBladmPFCOfc_without_linear']
# decoContGeneACCgBladmPFCOfcShuffle_with_linear = figure_4D_data['decoContGeneACCgBladmPFCOfcShuffle_with_linear']
# decoContGeneACCgBladmPFCOfcShuffle_without_linear = figure_4D_data['decoContGeneACCgBladmPFCOfcShuffle_without_linear']
# #%% plot figure 4D
# areas = ['BLA','ACCg','dmPFC','OFC']
# colors = ['#1f77b4', '#9467bd', 'none', 'gray', 'gray']
# with plt.style.context('style_paper.mplstyle'):
#     fig, ax = plt.subplots(figsize=(3.54, 3.45/2.2))  # Adjust aspect ratio for horizontal layout
#     for i, j in enumerate([1,0,2,3]):
#         plt.bar([i*1], decoStatGeneACCgBladmPFCOfc_with_linear[j], color=colors[0], width=0.25,edgecolor=colors[0],label =  'With linear mixed neurons')
#         plt.bar([i*1+0.3], decoStatGeneACCgBladmPFCOfc_without_linear[j], color=[], width=0.25,edgecolor=colors[0],label =  'Without linear mixed neurons')
#         plt.errorbar([i*1], [np.nanmean(decoStatGeneACCgBladmPFCOfcShuffle_with_linear[j])] , yerr=[np.nanstd(decoStatGeneACCgBladmPFCOfcShuffle_with_linear[j])], 
#                     linestyle='none', color='black', lw=0.1, capsize=0.5, label='Shuffled data ± 1 std')
#         plt.errorbar([i*1+0.3], [np.nanmean(decoStatGeneACCgBladmPFCOfcShuffle_without_linear[j])] , yerr=[np.nanstd(decoStatGeneACCgBladmPFCOfcShuffle_without_linear[j])], 
#                     linestyle='none', color='black', lw=0.1, capsize=0.5, label='Shuffled data ± 1 std')
#     plt.ylabel('State \ngeneralization')
#     # plt.legend(bbox_to_anchor = [0,1])
#     plt.xticks([0.15,1.15,2.15,3.15],areas)
#     fileName = 'fig4D_stateGeneChange.pdf'
#     # plt.savefig(fileName,dpi = 600)
# plt.show()

# with plt.style.context('style_paper.mplstyle'):
#     fig, ax = plt.subplots(figsize=(3.54, 3.45/2.2))  # Adjust aspect ratio for horizontal layout
    
#     for i, j in enumerate([1,0,2,3]):
#         plt.bar([i*1], decoContGeneACCgBladmPFCOfc_with_linear[j], color=colors[1], width=0.25,edgecolor=colors[1],label =  'With linear mixed neurons')
#         plt.bar([i*1+0.3], decoContGeneACCgBladmPFCOfc_without_linear[j], color=[], width=0.25,edgecolor=colors[1],label =  'Without linear mixed neurons')
#         plt.errorbar([i*1], [np.nanmean(decoContGeneACCgBladmPFCOfcShuffle_with_linear[j])] , yerr=[np.nanstd(decoContGeneACCgBladmPFCOfcShuffle_with_linear[j]) ], 
#                     linestyle='none', color='black', lw=0.1, capsize=0.5, label='Shuffled data ± 1 std')
#         plt.errorbar([i*1+0.3], [np.nanmean(decoContGeneACCgBladmPFCOfcShuffle_without_linear[j])] , yerr=[np.nanstd(decoContGeneACCgBladmPFCOfcShuffle_without_linear[j])], 
#                     linestyle='none', color='black', lw=0.1, capsize=0.5, label='Shuffled data ± 1 std')
#     plt.ylabel('Content\ngeneralization')
#     # plt.legend(bbox_to_anchor = [0,1])
#     plt.xticks([0.15,1.15,2.15,3.15],areas)
#     fileName = 'fig4D_contGeneChange.pdf'
#     # plt.savefig(fileName,dpi = 600)
# plt.show()
#%% --------- figure 5 ---------
#%% load figure 5A data
figure_5A_data = pkl.load(open('figure_5A_data.pkl', 'rb'))
edges_content_pre = figure_5A_data['edges_content_pre']
edges_content_fixation = figure_5A_data['edges_content_fixation']
edges_content_post = figure_5A_data['edges_content_post']
edges_state_pre = figure_5A_data['edges_state_pre']
edges_state_fixation = figure_5A_data['edges_state_fixation']
edges_state_post = figure_5A_data['edges_state_post']
#%% plot figure 5A
# Define 4 nodes (fixed positions)
node_labels = ["OFC", "dmPFC", "ACCg", "BLA"]
positions = {
    "OFC": (0, 0),
    "dmPFC": (1, 1),
    "ACCg": (2, 0),
    "BLA": (1, -1)
}

# Assign unique colors to each node
node_colors = {
    "OFC": "#FF7F00",  # Red
    "dmPFC": "#099D84",  # Blue
    "ACCg": "#CA2521",  # Green
    "BLA": "#456ACF"   # Purple
}
# Convert edges to coordinate pairs
"""
edge_coords = [([positions[start], positions[end]], significance) for start, end, significance in edges_content_pre]
# change to edges_content_fixation for content connections during fixation period
# change to edges_content_post for content connections during post period
# change to edges_state_pre for state connections during pre period
# change to edges_state_fixation for state connections during fixation period
# change to edges_state_post for state connections during post period
"""
edge_coords = [([positions[start], positions[end]], significance) for start, end, significance in edges_content_pre]
# Normalize significance values for color and width
vmin, vmax = 0, 0.5  # Set fixed colorbar range
norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
cmap = plt.cm.Greys  # Grayscale color map

# Prepare edge segments and styles
segments = []
colors = []
widths = []
min_width, max_width = 1, 10  # Min and max thickness

for (segment, sig) in edge_coords:
    segments.append(segment)
    colors.append(cmap(norm(sig)))  # Map significance to color
    widths.append(min_width + (max_width - min_width) * norm(sig))  # Scale width

# Plot with custom style
with plt.style.context('style_paper.mplstyle'):
    fig, ax = plt.subplots(figsize=(3.54/1.5,3.54/1.2))
    ax.set_aspect('equal')

    # Draw edges with gradient and significance scaling
    lc = mcoll.LineCollection(segments, colors=colors, linewidths=widths)
    ax.add_collection(lc)

    # Draw nodes with individual colors and black edges
    node_size = 4000  # Adjusted for better proportion
    for label, (x, y) in positions.items():
        ax.scatter(x, y, color=node_colors[label], s=node_size, edgecolors='white', linewidth=1, zorder=3)
        ax.text(x, y, label, fontsize=8, ha='center', va='center', color='black', fontweight='bold')

    # Add colorbar for edge significance with fixed range
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])  # Required for colorbar
    cbar = plt.colorbar(sm, ax=ax,orientation="horizontal")
    cbar.set_label("Cross Validated CC rhos")

    # Set fixed colorbar range
    sm.norm.vmin = vmin
    sm.norm.vmax = vmax
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-1.5, 1.5)
    # Remove all axes
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")  # Completely removes axis lines, labels, and ticks
    plt.tight_layout()
    fileName = 'fig_5A_CCA'+'edges_state_post'+'_func_conn'+'.pdf'
    # plt.savefig(fileName,bbox_inches="tight",dpi = 600)
plt.show()
#%% import figure 5B data
figure_5B_data = pkl.load(open('figure_5B_data.pkl', 'rb'))
content_directionality_index_mean = figure_5B_data['content_directionality_index_mean']
content_directionality_index_SEMs = figure_5B_data['content_directionality_index_SEMs']
state_directionality_index_mean = figure_5B_data['state_directionality_index_mean']
state_directionality_index_SEMs = figure_5B_data['state_directionality_index_SEMs']
#%% plot figure 5B
#% plot content Directionality index
with plt.style.context('style_paper.mplstyle'):
    fig, ax = plt.subplots(figsize=(3.54/2, 3.54/2))
    # Define y positions with more spacing for selected pairs
    y_positions = np.array([1, 2, 3, 4]) * 1.5  
    # Add alternating background colors for separation
    for i in range(len(y_positions)):
        ax.axhspan(y_positions[i] - 0.5, y_positions[i] + 0.5, color='lightgray' if i % 2 == 0 else 'white', alpha=0.3)
    # Plot bars with error bars
    ax.barh(y_positions, content_directionality_index_mean, xerr=content_directionality_index_SEMs, capsize=3, color='gray', edgecolor='black')
    # Set labels
    ax.set_xlabel('Directionality Index')
    ax.set_yticks(y_positions)
    # Define left and right y-tick labels for selected pairs
    ytick_labels_left = ['BLA → OFC', 'ACCg → OFC', 'ACCg → BLA', 'BLA → dmPFC']
    ytick_labels_right = ['OFC → BLA', 'OFC → ACCg', 'BLA → ACCg', 'dmPFC → BLA']
    ax.set_yticklabels(ytick_labels_left)
    # Add right-side y-axis with mirrored labels
    ax_right = ax.twinx()
    ax_right.set_yticks(y_positions)
    ax_right.set_yticklabels(ytick_labels_right)
    ax_right.set_ylim(ax.get_ylim())  # Match y-limits
    # Grid lines
    ax.xaxis.grid(True, linestyle='--', alpha=0.6)
    # Show the right y-axis line
    ax_right.spines['right'].set_visible(True)
    ax_right.spines['right'].set_color('black')  
    ax_right.spines['right'].set_linewidth(1)
    plt.tight_layout()
    fileName = 'fig5B_content_func_conn'+'.pdf'
    # plt.savefig(fileName, bbox_inches="tight", dpi=600)
plt.show()

#% plot state Directionality index
with plt.style.context('style_paper.mplstyle'):
    fig, ax = plt.subplots(figsize=(3.54/2, 3.54/2))
    # Define y positions with more spacing for the selected pairs
    y_positions = np.array([1, 2]) * 1.5  
    # Add alternating background colors
    for i in range(len(y_positions)):
        ax.axhspan(y_positions[i] - 0.5, y_positions[i] + 0.5, color='lightgray' if i % 2 == 0 else 'white', alpha=0.3)
    # Plot bars with error bars
    ax.barh(y_positions, state_directionality_index_mean, xerr=state_directionality_index_SEMs, capsize=3, color='gray', edgecolor='black')
    # Set labels
    ax.set_xlabel('Directionality Index')
    ax.set_yticks(y_positions)
    # Define left and right y-tick labels for selected pairs
    ytick_labels_left = ['ACCg → BLA', 'BLA → dmPFC']
    ytick_labels_right = ['BLA → ACCg', 'dmPFC → BLA']
    ax.set_yticklabels(ytick_labels_left)
    # Add right-side y-axis with mirrored labels
    ax_right = ax.twinx()
    ax_right.set_yticks(y_positions)
    ax_right.set_yticklabels(ytick_labels_right)
    ax_right.set_ylim(ax.get_ylim())
    ax.xaxis.grid(True, linestyle='--', alpha=0.6)
    ax_right.spines['right'].set_visible(True)
    ax_right.spines['right'].set_color('black')  
    ax_right.spines['right'].set_linewidth(1)
    fileName = 'fig5B_state_func_conn'+'.pdf'
    # plt.savefig(fileName, bbox_inches="tight", dpi=600)
plt.show()

# %%
