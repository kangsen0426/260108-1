function [Mdl,fMin,Convergence_curve,pos]  = optimize_fitrtrXGB(train_x_feature_label_norm,train_y_feature_label_norm,vaild_x_feature_label_norm,vaild_y_feature_label_norm,num_pop,num_iter,method_mti)
%  global train_x_feature_label_norm train_y_feature_label_norm vaild_x_feature_label_norm vaild_y_feature_label_norm
%  Mdl= fitrensemble(train_x_feature_label_norm,train_y_feature_label_norm,"NumLearningCycles",50,"LearnRate",1);
rng(1)
pop=num_pop;
M=num_iter;
LB=[10,1,1];
UB=[100,8,3];
nvars=length(LB);
fit_fitrensemble1=@fit_fitrtreebag;
if strcmp( method_mti,'PSO粒子群算法')==1
    [fMin,Mdl,Convergence_curve,pos]=PSO_PSO(pop,M,LB,UB,nvars,fit_fitrensemble1,train_x_feature_label_norm, train_y_feature_label_norm, vaild_x_feature_label_norm, vaild_y_feature_label_norm);
    
end
figure
disp('******************************')
disp('目标函数优化迭代数值为：')
disp(Convergence_curve)
plot(Convergence_curve,'--p','LineWidth',1.2,'Color',[160,123,194]./255)
xticks([1:length(Convergence_curve)])
title('optimize process')
xlabel('iter')
ylabel('fitness')
grid on
set(gca,"FontName","Times New Roman","FontSize",12,"LineWidth",1.2)
box off
disp('_________________________')
disp('优化超参数为:')
disp([method_mti, '优化 XGB:   ',"maxiter:",num2str(ceil(pos(1))),'   depth_max: ',num2str(ceil(pos(2))),'  min_child:',num2str(ceil(pos(3)))])
disp('_________________________')

end
function [fitness_value,Mdl]=fit_fitrtreebag(pop,train_x_feature_label_norm, train_y_feature_label_norm, vaild_x_feature_label_norm, vaild_y_feature_label_norm)
%    global train_x_feature_label_norm train_y_feature_label_norm vaild_x_feature_label_norm vaild_y_feature_label_norm
  % xgboost 参数
           paramters.maxiter=ceil(pop(1));        %最大迭代次数
           paramters.train_booster='gbtree';
            paramters.objective='reg:linear';
            paramters.depth_max=ceil(pop(2));    %最大深度   
            paramters.learn_rate=0.1;   %学习率
            paramters.min_child=ceil(pop(3));      %最小叶子
            paramters.subsample=0.95;  %采样
            paramters.colsample_bytree=1;
            paramters.num_parallel_tree=1;   
     Mdl = train_xgb(train_x_feature_label_norm, train_y_feature_label_norm, paramters);       
%     Mdl=TreeBagger(round(pop(1)),train_x_feature_label_norm,train_y_feature_label_norm,'Method','regression','MinLeafSize',round(pop(2)));  
    P_vaild_y_feature_label_norm=predict_xgb(Mdl,vaild_x_feature_label_norm);
    fitness_value=sum(abs(P_vaild_y_feature_label_norm-vaild_y_feature_label_norm))/length(vaild_y_feature_label_norm);
end


%%
%粒子群
function [gBestScore,Mdl_best,cg_curve,gBest]=PSO_PSO(N,Max_iteration,lb,ub,dim,fobj,train_x_feature_label_norm, train_y_feature_label_norm, vaild_x_feature_label_norm, vaild_y_feature_label_norm)

%PSO Infotmation
% if(max(size(ub)) == 1)
    UB=ub;
    LB=lb;
   ub = ub.*ones(1,dim);
   lb = lb.*ones(1,dim);  
% end

Vmax=6;
noP=N;
wMax=0.9;
wMin=0.6;
c1=2;
c2=2;

% Initializations
iter=Max_iteration;
vel=zeros(noP,dim);
pBestScore=zeros(noP);
pBest=zeros(noP,dim);
gBest=zeros(1,dim);
cg_curve=zeros(1,iter);
vel=zeros(N,dim);
pos=zeros(N,dim);

%Initialization
for i=1:size(pos,1) 
    for j=1:size(pos,2) 
        pos(i,j)=(ub(j)-lb(j))*rand()+lb(j);
        vel(i,j)=0.3*rand();
    end
end

for i=1:noP
    pBestScore(i)=inf;
end

% Initialize gBestScore for a minimization problem
 gBestScore=inf;
     
 [~,Mdl]=fobj(pos(1,:),train_x_feature_label_norm, train_y_feature_label_norm, vaild_x_feature_label_norm, vaild_y_feature_label_norm);
  Mdl_best=Mdl; 
for l=1:iter 
    
    % Return back the particles that go beyond the boundaries of the search
    % space
     Flag4ub=pos(i,:)>ub;
     Flag4lb=pos(i,:)<lb;
     pos(i,:)=(pos(i,:).*(~(Flag4ub+Flag4lb)))+ub.*Flag4ub+lb.*Flag4lb;
%      disp(pos)
    for i=1:size(pos,1)     
        %Calculate objective function for each particle
        [fitness,Mdl]=fobj(pos(i,:),train_x_feature_label_norm, train_y_feature_label_norm, vaild_x_feature_label_norm, vaild_y_feature_label_norm);

        if(pBestScore(i)>fitness)
            pBestScore(i)=fitness;
            pBest(i,:)=pos(i,:);
            Mdl_best=Mdl;
        end
        if(gBestScore>fitness)
            gBestScore=fitness;
            gBest=pos(i,:);
        end
    end

    %Update the W of PSO
    w=wMax-l*((wMax-wMin)/iter);
    %Update the Velocity and Position of particles
    for i=1:size(pos,1)
        for j=1:size(pos,2)       
            vel(i,j)=w*vel(i,j)+c1*rand()*(pBest(i,j)-pos(i,j))+c2*rand()*(gBest(j)-pos(i,j));
            
            if(vel(i,j)>Vmax)
                vel(i,j)=Vmax;
            end
            if(vel(i,j)<-Vmax)
                vel(i,j)=-Vmax;
            end            
            pos(i,j)=pos(i,j)+vel(i,j);
            if (pos(i,j)>UB(j))
                pos(i,j)=UB(j);
            elseif (pos(i,j)<LB(j))
                pos(i,j)=LB(j);
            end
        end
    end
    cg_curve(l)=gBestScore;
end

end
  % Apply the lower bound vector
  temp = s;
  I = temp < Lb;
  temp(I) = Lb(I);
  
  % Apply the upper bound vector 
  J = temp > Ub;
  temp(J) = Ub(J);
  % Update this new move 
  s = temp;
  s=round(s);
end