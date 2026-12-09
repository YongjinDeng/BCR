function draw_figure3_final()
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
outdir=fullfile(root,'figures'); T=readtable(fullfile(outdir,'Figure3_source_data.csv'),'TextType','string');
labels={'≤−10','−10:−5','−5:−2','−2:0','0:2','2:4','4:6','6:8','8:10','10:15','15:20','20:30','30:40','>40'};
T=sortrows(T,'band_index'); assert(height(T)==14); x=1:14;
assert(abs(sum(T.TRK_minus_GEO_contribution_mean)-(-0.123734131672))<1e-9);
assert(abs(sum(T.TRK_minus_Giso_contribution_mean)-0.570691995444)<1e-9);
fig=figure('Color','w','Units','inches','Position',[0.5 0.5 10 8.8],'Renderer','painters');
navy=[0.14 0.22 0.29]; teal=[0.08 0.43 0.52]; orange=[0.78 0.40 0.12]; purple=[0.43 0.37 0.63];
ax1=axes(fig,'Position',[0.16 0.70 0.81 0.23]); hold(ax1,'on');
patch(ax1,[0.5 4.5 4.5 0.5],[0 0 64 64],[0.98 0.92 0.86],'EdgeColor','none','FaceAlpha',0.5);
patch(ax1,[4.5 14.5 14.5 4.5],[0 0 64 64],[0.90 0.93 0.95],'EdgeColor','none','FaceAlpha',0.45);
fill(ax1,[x fliplr(x)],[T.dose_q25_EQD2_Gy' fliplr(T.dose_q75_EQD2_Gy')],[0.76 0.80 0.83],'EdgeColor','none','FaceAlpha',0.5);
plot(ax1,x,T.dose_mean_EQD2_Gy,'-o','Color',navy,'MarkerFaceColor',navy,'LineWidth',2.4,'MarkerSize',6);
xline(ax1,4.5,':','Color',[0.35 0.42 0.48],'LineWidth',1.3); text(ax1,0.8,6.5,'Inside envelope','Color',[0.72 0.35 0.08],'FontSize',10,'FontWeight','bold');
t=title(ax1,'A   Shared dose curve (patient-equal, n=61)','FontWeight','bold','FontSize',14); t.HorizontalAlignment='left'; ax1.TitleHorizontalAlignment='left';
ylabel(ax1,'Mean dose (Gy EQD2)'); xlim(ax1,[0.5 14.5]); ylim(ax1,[0 64]); set(ax1,'XTick',1:14,'XTickLabel',[],'FontSize',9,'Box','off','Layer','top'); grid(ax1,'on'); ax1.GridAlpha=.12; legend(ax1,{'Patient IQR','Mean'},'Location','northeast','Box','off');
ax2=axes(fig,'Position',[0.16 0.405 0.81 0.23]); hold(ax2,'on');
mm=[T.TRK_mass_mean T.GEO_HIST_mass_mean T.Giso_mass_mean]; b=bar(ax2,x,mm,'grouped','BarWidth',0.82); b(1).FaceColor=teal; b(2).FaceColor=orange; b(3).FaceColor=purple;
xline(ax2,4.5,':','Color',[0.35 0.42 0.48],'LineWidth',1.3); t=title(ax2,'B   Patient-equal representation-specific mass','FontWeight','bold','FontSize',14); t.HorizontalAlignment='left'; ax2.TitleHorizontalAlignment='left';
ylabel(ax2,'Mean kernel mass'); xlim(ax2,[0.5 14.5]); ylim(ax2,[0 0.47]); set(ax2,'XTick',1:14,'XTickLabel',[],'FontSize',9,'Box','off','Layer','top'); grid(ax2,'on'); ax2.GridAlpha=.12; legend(ax2,{'TRK','GEO_{HIST}','G_{iso}'},'Location','northwest','Orientation','horizontal','Box','off');
ax3=axes(fig,'Position',[0.16 0.105 0.81 0.23]); hold(ax3,'on');
gap=[T.TRK_minus_GEO_contribution_mean T.TRK_minus_Giso_contribution_mean]; b=bar(ax3,x,gap,'grouped','BarWidth',0.82); b(1).FaceColor=teal; b(2).FaceColor=orange;
xline(ax3,4.5,':','Color',[0.35 0.42 0.48],'LineWidth',1.3); yline(ax3,0,'-','Color',[0.15 0.18 0.20],'LineWidth',1.0); t=title(ax3,'C   Patient-equal signed gap contributions','FontWeight','bold','FontSize',14); t.HorizontalAlignment='left'; ax3.TitleHorizontalAlignment='left';
ylabel(ax3,'Mean contribution gap (Gy EQD2)'); xlabel(ax3,'Signed distance band (mm; ordered categories)'); lim=max(abs(gap(:)))*1.18; ylim(ax3,[-lim lim]); xlim(ax3,[0.5 14.5]); set(ax3,'XTick',x,'XTickLabel',labels,'FontSize',9,'Box','off','Layer','top'); xtickangle(ax3,35); grid(ax3,'on'); ax3.GridAlpha=.12; legend(ax3,{'TRK−GEO_{HIST}','TRK−G_{iso}'},'Location','south','Orientation','horizontal','Box','off');
exportgraphics(fig,fullfile(outdir,'Figure3.pdf'),'ContentType','vector'); exportgraphics(fig,fullfile(outdir,'Figure3.png'),'Resolution',600); close(fig);
fid=fopen(fullfile(root,'00_INTERNAL_CHECKS','Figure3_generation_final.log'),'w'); fprintf(fid,'patient-equal 14-band contribution sum TRK-GEO=%.12f\nTRK-Giso=%.12f\n',sum(T.TRK_minus_GEO_contribution_mean),sum(T.TRK_minus_Giso_contribution_mean)); fprintf(fid,'patient-equal dose band >40 mm mean=%.12f\n',T.dose_mean_EQD2_Gy(14)); fclose(fid);
end


