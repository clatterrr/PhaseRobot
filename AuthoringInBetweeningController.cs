using UnityEngine;
using ONNX;
using System;
using UltimateIK;
using Unity.Barracuda;
using System.Collections.Generic;
using System.IO;

namespace AnimationAuthoring
{
	public class AuthoringInBetweeningController : NeuralONNXAnimation
	{
		public enum PHASES {NoPhases, LocalPhases, DeepPhases};
		public Authoring Authoring;
		public PHASES PhaseSelection = PHASES.DeepPhases;
		public bool ModelIncludesStyleLabels = false;
		[Range (0,1)] public float LerpDurationFactor = 0.25f;
		//[Range (0,0.25f)] public float SampleOffset = 0.1f;
		[Range (0,1)] public float TrajectoryControl = 0.9f;
		[Range (0,1)] public float TrajectoryCorrection = 0.9f;
		public float StartTimestamp = 0f;
		public bool LerpInputPose = true;
		public bool BlendToTargetSpace = true;
		public bool Postprocessing = true;
		public Camera Camera = null;
		public bool DrawGating = true;
		public bool DrawGUI = true;
		public bool DrawDebug = true;
		public bool ShowBiDirectional = true;

		private TimeSeries TimeSeries;
		private RootSeries RootSeries;
		private StyleSeries StyleSeries;
		private ContactSeries ContactSeries;
		private PhaseSeries PhaseSeries;
		private int Channels = 5;
		private DeepPhaseSeries DeepPhaseSeries;
		private float ContactPower = 3f;
		private float BoneContactThreshold = 0.5f;
		private float RootTimestamp = 0f;
		private float InBetweeningTime = 0f;
		private float[] TimeDeltas = null;
		private List<float[]> GatingHistory = new List<float[]>();
		private int FrameCounter = 0;
		private ControlPoint NextCP;
		private InputPoseData InputPose;
		private Matrix4x4 PredictedRoot;
		private Matrix4x4[] RootTrajectoryPrediction;
		private Matrix4x4[] TargetTrajectoryPrediction; 
		private Matrix4x4 PredictedTargetRoot;
		private Matrix4x4[] RootPosePrediction; 
		private Matrix4x4[] TargetPosePrediction; 

		// IK
		private IK LeftHandIK;
		private IK RightHandIK;
		private IK LeftFootIK;
		private IK RightFootIK;
		private Camera GetCamera()
		{
			return Camera == null ? Camera.main : Camera;
		}
		Path Path
			{
				get
				{
					return Authoring.path;
				}
		}

		protected override void Setup()
		{	
			if(Authoring == null) {
				Debug.LogWarning("Animation Authoring is not linked to " + name);
			}
			if(NeuralNetwork.Model == null) {
				Debug.LogWarning("Neural Network is not linked in " + name);
			}
			for(int i = 0; i < Path.ControlPoints.Count; i++) {
				if(!Path.ControlPoints[i].HasModule<IKModule>()) {
					Debug.LogWarning("ControlPoint " + i + " has no IK Module");
				}
			}

			TimeSeries = new TimeSeries(6, 6, 1f, 1f, 5);
			RootSeries = new RootSeries(TimeSeries, transform);
			StyleSeries = new StyleSeries(TimeSeries, new string[] { "Move", "Aim", "Crawl" }, new float[] { 1f, 0f, 0f});
			if(Authoring.StyleInfos.Count < StyleSeries.Styles.Length-1){
				Debug.LogWarning(name + " has " + (StyleSeries.Styles.Length-1) + " Styles, but " + Authoring.name + " has " + Authoring.StyleInfos.Count + ".");
			}
			string[] contactBones = new string[0];
			if(Authoring.Topology == TOPOLOGY.Biped){
				contactBones = new string[] {"Hips", "LeftHand", "RightHand", "LeftFoot", "RightFoot"};
			}
			if(Authoring.Topology == TOPOLOGY.Quadruped){
				contactBones = new string[] {"LeftHandSite", "RightHandSite", "LeftFootSite", "RightFootSite"};
			}
			ContactSeries = new ContactSeries(TimeSeries, contactBones);

			if(PhaseSelection == PHASES.LocalPhases) {
				PhaseSeries = new PhaseSeries(TimeSeries, contactBones);
			} else if(PhaseSelection == PHASES.DeepPhases) {
				DeepPhaseSeries = new DeepPhaseSeries(TimeSeries, Channels);
			}

			TimeDeltas = new float[TimeSeries.KeyCount];

			//Set Character to Start Keyframe
			Actor.transform.position = Path.Points[Path.GetPointIndex(StartTimestamp)].GetPosition();
			Actor.transform.LookAt(Path.Points[Path.GetPointIndex(StartTimestamp + Path.TimeDelta)].GetPosition());
			ControlPoint start = Path.GetControlPoint(StartTimestamp, 0);
			IKModule startKeyFrame = start.GetModule<IKModule>();
			for (int i = 0; i < Actor.Bones.Length; i++)
			{
				Actor.Bones[i].SetVelocity(startKeyFrame.TargetPoseVelocities[i]);
				Actor.Bones[i].GetTransform().position = startKeyFrame.TargetPoseTransformations[i].GetPosition();
				Actor.Bones[i].GetTransform().rotation = Quaternion.LookRotation(startKeyFrame.TargetPoseTransformations[i].GetForward(), startKeyFrame.TargetPoseTransformations[i].GetUp());
			}
			
			//Set Trajectory
			for (int i = 0; i < TimeSeries.Pivot; i++)
			{
				Point point = Path.GetPoint(StartTimestamp);
				RootSeries.SetPosition(i, point.GetPosition());
				RootSeries.SetDirection(i, point.GetDirection());
				RootSeries.SetVelocity(i, Path.CalculatePointVelocity(StartTimestamp, Path.TimeDelta));
			}

			for (int i = TimeSeries.Pivot; i < TimeSeries.Samples.Length; i++)
			{
				float timestamp = StartTimestamp + ((i - TimeSeries.Pivot) / Framerate);
				Point point = Path.GetPoint(timestamp);

				RootSeries.SetPosition(i, point.GetPosition());
				RootSeries.SetDirection(i, point.GetDirection());
				RootSeries.SetVelocity(i, Path.CalculatePointVelocity(timestamp, Path.TimeDelta));
			}

			//Set start on path
			RootTimestamp = StartTimestamp;
			FrameCounter = (int) (RootTimestamp * Framerate);
			NextCP = Path.GetControlPoint(RootTimestamp, 1);

			RootTrajectoryPrediction = new Matrix4x4[TimeSeries.FutureKeys+1];
			TargetTrajectoryPrediction = new Matrix4x4[TimeSeries.FutureKeys+1];
			RootPosePrediction = new Matrix4x4[Actor.Bones.Length];
			TargetPosePrediction = new Matrix4x4[Actor.Bones.Length];

			if(Authoring.Topology == TOPOLOGY.Biped){
				LeftHandIK = IK.Create(Actor.FindTransform("LeftShoulder"), Actor.GetBoneTransforms("LeftHand"));
				RightHandIK = IK.Create(Actor.FindTransform("RightShoulder"), Actor.GetBoneTransforms("RightHand"));
				LeftFootIK = IK.Create(Actor.FindTransform("LeftUpLeg"), Actor.GetBoneTransforms("LeftFoot"));
				RightFootIK = IK.Create(Actor.FindTransform("RightUpLeg"), Actor.GetBoneTransforms("RightFoot"));
			}
			if(Authoring.Topology == TOPOLOGY.Quadruped){
				LeftHandIK = IK.Create(Actor.FindTransform("LeftForeArm"), Actor.GetBoneTransforms("LeftHandSite"));
				RightHandIK = IK.Create(Actor.FindTransform("RightForeArm"), Actor.GetBoneTransforms("RightHandSite"));
				LeftFootIK = IK.Create(Actor.FindTransform("LeftLeg"), Actor.GetBoneTransforms("LeftFootSite"));
				RightFootIK = IK.Create(Actor.FindTransform("RightLeg"), Actor.GetBoneTransforms("RightFootSite"));
			}

			RootSeries.DrawGUI = DrawGUI;
			StyleSeries.DrawGUI = DrawGUI;
			ContactSeries.DrawGUI = DrawGUI;
			if(PhaseSelection == PHASES.LocalPhases) PhaseSeries.DrawGUI = DrawGUI;
			if(PhaseSelection == PHASES.DeepPhases) DeepPhaseSeries.DrawGUI = DrawGUI;
			RootSeries.DrawScene = DrawDebug;
			StyleSeries.DrawScene = DrawDebug;
			ContactSeries.DrawScene = DrawDebug;
			if(PhaseSelection == PHASES.LocalPhases) PhaseSeries.DrawScene = DrawDebug;
			if(PhaseSelection == PHASES.DeepPhases) DeepPhaseSeries.DrawScene = DrawDebug;
		}
		
		private void SetRootTimestamp(){
			FrameCounter++;
			NextCP = Path.GetControlPoint(RootTimestamp, 1);
			float deltaUpdate = (1f/Framerate) * FrameCounter;
			float tClosest = Path.GetClosestTimeOnPath(Actor.GetRoot().GetWorldMatrix().GetPosition());
			float tUpdate = deltaUpdate;
			RootTimestamp = Path.isLooping ? tUpdate % Path.GetTotalTime() : tUpdate;
		}
	/// <summary>
	/// 混合输入姿态和目标姿态
	/// 在接近目标姿态时，平滑地从当前输入姿态过渡到目标姿态
	/// </summary>
	private void BlendInputTarget(){
		//BLENDING STATE
		IKModule ikModule = NextCP.GetModule<IKModule>();
		float lerpDuration = LerpDurationFactor * Path.TimeInterval;
		float timeElapsed = GetDeltaTimeOffset();
		
		Debug.Log($"[BlendInputTarget] 输入姿态混合: lerpDuration={lerpDuration}, timeElapsed={timeElapsed}");
		
		if (timeElapsed < lerpDuration) //0.5 * 30 = 15 samples
		{
			float weight = timeElapsed / lerpDuration;
			Debug.Log($"[BlendInputTarget]   混合权重: {weight} (0=当前姿态, 1=目标姿态)");

			Matrix4x4 targetRoot = ikModule.GetTargetRoot();
			float sampleOffset = weight * Path.TimeInterval;
			Point p = Path.GetPoint(Path.GetControlPointTimestamp(RootTimestamp, 0) + sampleOffset);
			
			// 在当前控制点和下一个控制点的目标姿态之间进行线性插值
			Matrix4x4[] linearPose = new Matrix4x4[InputPose.Transformations.Length];
			Vector3[] linearVel = new Vector3[InputPose.BoneVelocities.Length];
			Debug.Log($"[BlendInputTarget]   线性插值: 从当前控制点姿态到下一个控制点姿态");
			Debug.Log($"[BlendInputTarget]   当前控制点: {Path.GetControlPoint(RootTimestamp, 0).Authoring.name}");
			Debug.Log($"[BlendInputTarget]   下一个控制点: {NextCP.Authoring.name}");
			
			for(int i = 0; i<linearPose.Length; i++) {
				linearPose[i] = Utility.Interpolate(Path.GetControlPoint(RootTimestamp, 0).GetModule<IKModule>().TargetPoseTransformations[i], ikModule.TargetPoseTransformations[i], weight);
				linearVel[i] = Vector3.Lerp(Path.GetControlPoint(RootTimestamp, 0).GetModule<IKModule>().TargetPoseVelocities[i], ikModule.TargetPoseVelocities[i], weight);
			}
			Matrix4x4 inputRoot = ikModule.GetTargetRoot(linearPose);

			// 将插值后的姿态转换到路径上的对应点
			for(int i = 0; i<InputPose.Transformations.Length; i++) {
				InputPose.Transformations[i] = linearPose[i].TransformationFromTo(inputRoot, p.GetTransformation());
				InputPose.BoneVelocities[i] = linearVel[i].GetDirectionFromTo(inputRoot, p.GetTransformation());
			}
			InputPose.Root = ikModule.GetTargetRoot(InputPose.Transformations);
			
			Debug.Log($"[BlendInputTarget]   混合完成: InputPose已更新，根节点位置={InputPose.Root.GetPosition()}");
		} else {
			Debug.Log($"[BlendInputTarget]   跳过混合: timeElapsed >= lerpDuration，直接使用目标姿态");
		}
	}

	/// <summary>
	/// 控制方法：更新输入姿态和轨迹数据
	/// 这个方法在Feed()之前调用，准备神经网络的输入数据
	/// </summary>
	private void Control()
	{
		SetRootTimestamp();
		
		// 更新当前和下一个控制点的可视化状态
		Path.GetControlPoint(RootTimestamp, 0).GetModule<IKModule>().VisualizeTargetPose = false;
		Path.GetControlPoint(RootTimestamp, 0).GetModule<IKModule>().ApplyCharacter();
		Path.GetControlPoint(RootTimestamp, 1).GetModule<IKModule>().VisualizeTargetPose = true;
		Path.GetControlPoint(RootTimestamp, 1).GetModule<IKModule>().ApplyCharacter();

		// 从下一个控制点的IKModule获取目标姿态数据
		// 这是神经网络输入中"目标姿态骨骼数据"的主要数据源
		IKModule ikModule = NextCP.GetModule<IKModule>();
		Debug.Log($"[Control] ========== 准备目标姿态数据 ==========");
		Debug.Log($"[Control] 从IKModule获取目标姿态: ControlPoint={NextCP.Authoring.name}");
		Debug.Log($"[Control]   TargetPoseTransformations数量: {ikModule.TargetPoseTransformations.Length}");
		Debug.Log($"[Control]   TargetPoseVelocities数量: {ikModule.TargetPoseVelocities.Length}");
		Debug.Log($"[Control]   数据来源: IKModule.LoadFrame() -> 从MotionData加载 -> 转换到ControlPoint空间");
		
		// 创建InputPoseData，包含目标姿态的所有骨骼变换、根节点和速度
		// 这些数据将作为神经网络的输入（第三部分：目标姿态骨骼数据）
		InputPose = new InputPoseData(ikModule.TargetPoseTransformations, ikModule.GetTargetRoot(), ikModule.TargetPoseVelocities);
		Debug.Log($"[Control]   InputPose创建完成: 骨骼数量={InputPose.Transformations.Length}, 根节点位置={InputPose.Root.GetPosition()}");
		
		if(LerpInputPose)
		{
			// 如果启用输入姿态混合，在输入姿态和目标姿态之间进行线性插值
			// 这可以平滑过渡，避免突然的姿态变化
			Debug.Log($"[Control]   启用输入姿态混合 (LerpInputPose=true)");
			BlendInputTarget();
		} else {
			Debug.Log($"[Control]   跳过输入姿态混合 (LerpInputPose=false)");
		}

		// 更新过去状态的历史数据
		RootSeries.Increment(0, TimeSeries.Samples.Length - 1);
		StyleSeries.Increment(0, TimeSeries.Samples.Length - 1);

		// 更新未来轨迹数据
		// 这些数据将作为神经网络的输入（第一部分：时间序列根轨迹数据）
		int loopIndex = 0;
		Debug.Log($"[Control] 更新未来轨迹数据: 从索引{TimeSeries.Pivot}到{TimeSeries.Samples.Length - 1}");
		//Trajectory
		for (int i = TimeSeries.Pivot; i < TimeSeries.Samples.Length; i++)
		{
			float timestamp = RootTimestamp + (float)(loopIndex * Path.TimeDelta);
			Point point = Path.GetPoint(timestamp);

			//Root Positions
			RootSeries.SetPosition(i,
				Vector3.Lerp(
					RootSeries.GetPosition(i),
					point.GetPosition(),
					TrajectoryControl
				)
			);

			//Root Rotations
			RootSeries.SetDirection(i,
				Vector3.Slerp(
					RootSeries.GetDirection(i),
					point.GetDirection(),
					TrajectoryControl
				)
			);

			//Root Velocities
			RootSeries.SetVelocity(i,
				Vector3.Lerp(
					RootSeries.GetVelocity(i),
					Path.CalculatePointVelocity(timestamp, Path.TimeDelta),
					TrajectoryControl
				)
			);
			loopIndex += 1;
		}
		Debug.Log($"[Control] 轨迹数据更新完成: 使用TrajectoryControl={TrajectoryControl}进行插值");
		
		if(ModelIncludesStyleLabels) {
			//Action Values
			// 如果模型包含风格标签，更新风格值
			loopIndex = 0;
			for (int i = TimeSeries.Pivot; i < TimeSeries.Samples.Length; i++)
			{
				float timestamp = RootTimestamp + (float)(loopIndex * Path.TimeDelta);
				Point point = Path.GetPoint(timestamp);
			
				for (int j = 0; j < StyleSeries.Styles.Length; j++)
				{
					StyleSeries.Values[i][j] = Mathf.Lerp(
						StyleSeries.Values[i][j],
						Path.CalculatePointStyleValue(timestamp, j),
						TrajectoryControl
					);
				}
				loopIndex += 1;
			} 
		}

		Debug.Log($"[Control] ========== 控制数据准备完成 ==========");
	}

	/// <summary>
	/// 将输入数据传递给神经网络
	/// 输入数据按以下顺序组织：
	/// 1. 时间序列根轨迹数据（13个关键点 × 7个值 = 91个值）
	/// 2. 当前角色骨骼数据（骨骼数量 × 12个值）
	/// 3. 目标姿态骨骼数据（骨骼数量 × 12个值）
	/// 4. 接触状态数据（7个关键点 × 接触骨骼数量）
	/// 5. 相位对齐特征（可选，取决于相位模式）
	/// </summary>
	/// <summary>
	/// 辅助方法：格式化输入数据输出，用于Debug.Log
	/// 显示数据类型、维度、前几个数值、索引区间等信息
	/// </summary>
	private void LogFeedData(string dataCategory, string dataType, int startIndex, int endIndex, int expectedCount, 
		System.Func<float[]> getDataArray = null, System.Func<string> getDataInfo = null)
	{
		int actualCount = endIndex - startIndex;
		string indexRange = $"[{startIndex}..{endIndex-1}]";
		string status = actualCount == expectedCount ? "✓" : "✗";
		
		// 主行：类别、类型、维度、索引区间
		Debug.Log($"[Feed] {status} {dataCategory}");
		Debug.Log($"[Feed]   ├─ 数据类型: {dataType}");
		Debug.Log($"[Feed]   ├─ 维度: {actualCount} / {expectedCount} {(actualCount == expectedCount ? "" : "⚠️维度不匹配")}");
		Debug.Log($"[Feed]   ├─ 索引区间: {indexRange}");
		
		// 显示数据信息
		if(getDataInfo != null) {
			Debug.Log($"[Feed]   ├─ 说明: {getDataInfo()}");
		}
		
		// 显示前几个数值（如果有数据数组）
		if(getDataArray != null) {
			float[] data = getDataArray();
			if(data != null && data.Length > 0) {
				int previewCount = Mathf.Min(8, data.Length);
				List<string> previewValues = new List<string>();
				for(int i = 0; i < previewCount; i++) {
					previewValues.Add(data[i].ToString("F4"));
				}
				string preview = string.Join(", ", previewValues);
				if(data.Length > previewCount) {
					preview += $" ... (共{data.Length}个值)";
				}
				
				// 检查NaN和全0
				bool hasNaN = System.Array.Exists(data, x => float.IsNaN(x) || float.IsInfinity(x));
				bool allZero = System.Array.TrueForAll(data, x => Mathf.Abs(x) < 0.0001f);
				List<string> warnings = new List<string>();
				if(hasNaN) warnings.Add("⚠️包含NaN/Infinity");
				if(allZero) warnings.Add("⚠️全为0");
				
				Debug.Log($"[Feed]   └─ 前{previewCount}个值: [{preview}]{(warnings.Count > 0 ? " | " + string.Join(", ", warnings) : "")}");
			}
		}
	}

	/// <summary>
	/// 辅助方法：格式化输出数据输出，用于Debug.Log
	/// 显示数据类型、维度、前几个数值、索引区间等信息
	/// </summary>
	private void LogReadData(string dataCategory, string dataType, int startIndex, int endIndex, int expectedCount, 
		System.Func<float[]> getDataArray = null, System.Func<string> getDataInfo = null)
	{
		int actualCount = endIndex - startIndex;
		string indexRange = $"[{startIndex}..{endIndex-1}]";
		string status = actualCount == expectedCount ? "✓" : "✗";
		
		// 主行：类别、类型、维度、索引区间
		Debug.Log($"[Read] {status} {dataCategory}");
		Debug.Log($"[Read]   ├─ 数据类型: {dataType}");
		Debug.Log($"[Read]   ├─ 维度: {actualCount} / {expectedCount} {(actualCount == expectedCount ? "" : "⚠️维度不匹配")}");
		Debug.Log($"[Read]   ├─ 索引区间: {indexRange}");
		
		// 显示数据信息
		if(getDataInfo != null) {
			Debug.Log($"[Read]   ├─ 说明: {getDataInfo()}");
		}
		
		// 显示前几个数值（如果有数据数组）
		if(getDataArray != null) {
			float[] data = getDataArray();
			if(data != null && data.Length > 0) {
				int previewCount = Mathf.Min(8, data.Length);
				List<string> previewValues = new List<string>();
				for(int i = 0; i < previewCount; i++) {
					previewValues.Add(data[i].ToString("F4"));
				}
				string preview = string.Join(", ", previewValues);
				if(data.Length > previewCount) {
					preview += $" ... (共{data.Length}个值)";
				}
				
				// 检查NaN和全0
				bool hasNaN = System.Array.Exists(data, x => float.IsNaN(x) || float.IsInfinity(x));
				bool allZero = System.Array.TrueForAll(data, x => Mathf.Abs(x) < 0.0001f);
				List<string> warnings = new List<string>();
				if(hasNaN) warnings.Add("⚠️包含NaN/Infinity");
				if(allZero) warnings.Add("⚠️全为0");
				
				Debug.Log($"[Read]   └─ 前{previewCount}个值: [{preview}]{(warnings.Count > 0 ? " | " + string.Join(", ", warnings) : "")}");
			}
		}
	}

	/// <summary>
	/// 将输入数据传递给神经网络
	/// 输入数据按以下顺序组织：
	/// 1. 时间序列根轨迹数据（13个关键点 × 7个值 = 91个值）
	/// 2. 当前角色骨骼数据（骨骼数量 × 12个值）
	/// 3. 目标姿态骨骼数据（骨骼数量 × 12个值）
	/// 4. 接触状态数据（7个关键点 × 接触骨骼数量）
	/// 5. 相位对齐特征（可选，取决于相位模式）
	/// </summary>
	protected override void Feed()
	{
		Control();

			Feed2();
			return;

		if(NeuralNetwork.Model == null) { return; }
		
		// 获取当前根节点和目标根节点的变换矩阵
		Matrix4x4 root = Actor.GetRoot().GetWorldMatrix();
		ONNX.ONNXNetwork.ONNXInference session = (ONNX.ONNXNetwork.ONNXInference)NeuralNetwork.GetSession();
		
		Debug.Log($"[Feed] ========== 开始输入数据 ==========");
		Debug.Log($"[Feed] 骨骼数量:{Actor.Bones.Length} | 接触骨骼:{ContactSeries.Bones.Length} | 关键点:{TimeSeries.KeyCount}");

		// ========== 第一部分：时间序列根轨迹数据 ==========
		// 输入13个时间关键点的根轨迹信息（6个过去 + 1个当前 + 6个未来）
		// 每个关键点包含7个值：位置(XZ) + 方向(XZ) + 速度(XZ) + 时间偏移量
		// 如果包含风格标签，每个关键点额外输入StyleSeries.Styles.Length个值
		// 总计：TimeSeries.KeyCount × (7 + (ModelIncludesStyleLabels ? StyleSeries.Styles.Length : 0))个值
		int part1StartIndex = session != null ? session.Pivot : 0;
		int styleCount = ModelIncludesStyleLabels && StyleSeries != null ? StyleSeries.Styles.Length : 0;
		int part1ExpectedCount = TimeSeries.KeyCount * (7 + styleCount);
		
		// 收集第一部分的数据用于预览
		List<float> part1Data = new List<float>();
		
		for (int i = 0; i < TimeSeries.KeyCount; i++)
		{
			int index = TimeSeries.GetKey(i).Index;
			
			// 1. 根位置（XZ平面，2个值）
			Vector3 position = RootSeries.GetPosition(index).GetRelativePositionTo(InputPose.Root);
			NeuralNetwork.FeedXZ(position);
			part1Data.Add(position.x); part1Data.Add(position.z);
			
			// 2. 根方向（XZ平面，2个值）
			Vector3 direction = RootSeries.GetDirection(index).GetRelativeDirectionTo(InputPose.Root);
			NeuralNetwork.FeedXZ(direction);
			part1Data.Add(direction.x); part1Data.Add(direction.z);
			
			// 3. 根速度（XZ平面，2个值）
			Vector3 velocity = RootSeries.Velocities[index].GetRelativeDirectionTo(InputPose.Root);
			NeuralNetwork.FeedXZ(velocity);
			part1Data.Add(velocity.x); part1Data.Add(velocity.z);
			
			// 4. 时间偏移量（1个值）
			float t = Path.TimeInterval - GetDeltaTimeOffset() - TimeSeries.GetKey(i).Timestamp;
			NeuralNetwork.Feed(t);
			TimeDeltas[i] = t;
			part1Data.Add(t);

			if(ModelIncludesStyleLabels && StyleSeries != null)
			{
				// 风格标签（StyleSeries.Styles.Length个值，通常为3个：Move, Aim, Crawl）
				float[] styleValues = StyleSeries.Values[index];
				NeuralNetwork.Feed(styleValues);
				part1Data.AddRange(styleValues);
			}
		}
		int part1EndIndex = session != null ? session.Pivot : 0;
		string part1Info = $"每个关键点: 位置XZ(2) + 方向XZ(2) + 速度XZ(2) + 时间偏移(1)";
		if(styleCount > 0) {
			part1Info += $" + 风格标签({styleCount})";
		}
		part1Info += $" = {7 + styleCount}个值 × {TimeSeries.KeyCount}个关键点";
		LogFeedData(
			"【第一部分】时间序列根轨迹数据",
			"float[] (XZ平面" + (styleCount > 0 ? " + 风格标签" : "") + ")",
			part1StartIndex,
			part1EndIndex,
			part1ExpectedCount,
			() => part1Data.ToArray(),
			() => part1Info
		);

		// ========== 第二部分：当前角色骨骼数据 ==========
		// 输入当前角色的所有骨骼信息
		// 每个骨骼包含12个值：位置(3) + 前向方向(3) + 上向方向(3) + 速度(3)
		// 总计：骨骼数量 × 12个值
		int part2StartIndex = session != null ? session.Pivot : 0;
		int part2ExpectedCount = Actor.Bones.Length * 12;
		
		// 收集第二部分的数据用于预览
		List<float> part2Data = new List<float>();
		
		for (int i = 0; i < Actor.Bones.Length; i++)
		{
			// 1. 骨骼位置（3个值：x, y, z）
			Vector3 bonePosition = Actor.Bones[i].GetTransform().position.GetRelativePositionTo(root);
			NeuralNetwork.Feed(bonePosition);
			part2Data.Add(bonePosition.x); part2Data.Add(bonePosition.y); part2Data.Add(bonePosition.z);
			
			// 2. 骨骼前向方向（3个值：x, y, z）
			Vector3 boneForward = Actor.Bones[i].GetTransform().forward.GetRelativeDirectionTo(root);
			NeuralNetwork.Feed(boneForward);
			part2Data.Add(boneForward.x); part2Data.Add(boneForward.y); part2Data.Add(boneForward.z);
			
			// 3. 骨骼上向方向（3个值：x, y, z）
			Vector3 boneUp = Actor.Bones[i].GetTransform().up.GetRelativeDirectionTo(root);
			NeuralNetwork.Feed(boneUp);
			part2Data.Add(boneUp.x); part2Data.Add(boneUp.y); part2Data.Add(boneUp.z);
			
			// 4. 骨骼速度（3个值：x, y, z）
			Vector3 boneVelocity = Actor.Bones[i].GetVelocity().GetRelativeDirectionTo(root);
			NeuralNetwork.Feed(boneVelocity);
			part2Data.Add(boneVelocity.x); part2Data.Add(boneVelocity.y); part2Data.Add(boneVelocity.z);
		}
		int part2EndIndex = session != null ? session.Pivot : 0;
		LogFeedData(
			"【第二部分】当前角色骨骼数据",
			"Vector3[]",
			part2StartIndex,
			part2EndIndex,
			part2ExpectedCount,
			() => part2Data.ToArray(),
			() => $"每个骨骼: 位置(3) + 前向(3) + 上向(3) + 速度(3) = 12个值 × {Actor.Bones.Length}个骨骼"
		);

		// ========== 第三部分：目标姿态骨骼数据 ==========
		// 输入目标姿态的所有骨骼信息
		// 每个骨骼包含12个值：位置(3) + 前向方向(3) + 上向方向(3) + 速度(3)
		// 总计：骨骼数量 × 12个值
		// 数据来源：InputPose (来自IKModule的TargetPoseTransformations和TargetPoseVelocities)
		int part3StartIndex = session != null ? session.Pivot : 0;
		int part3ExpectedCount = InputPose.Transformations.Length * 12;
		
		// 收集第三部分的数据用于预览
		List<float> part3Data = new List<float>();
		
		for (int i = 0; i < InputPose.Transformations.Length; i++)
		{
			// 1. 目标骨骼位置（3个值：x, y, z）
			Vector3 targetPosition = InputPose.Transformations[i].GetPosition().GetRelativePositionTo(root);
			NeuralNetwork.Feed(targetPosition);
			part3Data.Add(targetPosition.x); part3Data.Add(targetPosition.y); part3Data.Add(targetPosition.z);
			
			// 2. 目标骨骼前向方向（3个值：x, y, z）
			Vector3 targetForward = InputPose.Transformations[i].GetForward().GetRelativeDirectionTo(root);
			NeuralNetwork.Feed(targetForward);
			part3Data.Add(targetForward.x); part3Data.Add(targetForward.y); part3Data.Add(targetForward.z);
			
			// 3. 目标骨骼上向方向（3个值：x, y, z）
			Vector3 targetUp = InputPose.Transformations[i].GetUp().GetRelativeDirectionTo(root);
			NeuralNetwork.Feed(targetUp);
			part3Data.Add(targetUp.x); part3Data.Add(targetUp.y); part3Data.Add(targetUp.z);
			
			// 4. 目标骨骼速度（3个值：x, y, z）
			Vector3 targetVelocity = InputPose.BoneVelocities[i].GetRelativeDirectionTo(root);
			NeuralNetwork.Feed(targetVelocity);
			part3Data.Add(targetVelocity.x); part3Data.Add(targetVelocity.y); part3Data.Add(targetVelocity.z);
		}
		int part3EndIndex = session != null ? session.Pivot : 0;
		LogFeedData(
			"【第三部分】目标姿态骨骼数据",
			"Vector3[]",
			part3StartIndex,
			part3EndIndex,
			part3ExpectedCount,
			() => part3Data.ToArray(),
			() => $"每个骨骼: 位置(3) + 前向(3) + 上向(3) + 速度(3) = 12个值 × {InputPose.Transformations.Length}个骨骼 | 来源:IKModule"
		);

		// ========== 第四部分：接触状态数据 ==========
		// 输入过去和当前时间关键点的接触状态
		// 对于每个时间关键点（共7个：6个过去 + 1个当前），输入每个接触骨骼的接触值
		// 接触值范围：0-1，0表示未接触，1表示完全接触
		// 总计：7个关键点 × 接触骨骼数量（通常为5个） = 35个值
		int part4StartIndex = session != null ? session.Pivot : 0;
		int part4ExpectedCount = (TimeSeries.PivotKey + 1) * ContactSeries.Bones.Length;
		
		// 收集第四部分的数据用于预览
		List<float> part4Data = new List<float>();
		
		for (int i = 0; i <= TimeSeries.PivotKey; i++)
		{
			int index = TimeSeries.GetKey(i).Index;
			float[] contactValues = ContactSeries.Values[index];
			NeuralNetwork.Feed(contactValues);
			part4Data.AddRange(contactValues);
		}
		int part4EndIndex = session != null ? session.Pivot : 0;
		LogFeedData(
			"【第四部分】接触状态数据",
			"float[]",
			part4StartIndex,
			part4EndIndex,
			part4ExpectedCount,
			() => part4Data.ToArray(),
			() => $"{TimeSeries.PivotKey + 1}个关键点 × {ContactSeries.Bones.Length}个接触骨骼 = {part4ExpectedCount}个值 | 骨骼:[{string.Join(",", ContactSeries.Bones)}]"
		);

		// ========== 第五部分：相位对齐特征（可选） ==========
		// 根据相位选择模式，输入不同的相位特征
		int part5StartIndex = session != null ? session.Pivot : 0;
		int part5ExpectedCount = 0;
		string part5Type = "无";
		float[] part5DataArray = null;
		
		if(PhaseSelection == PHASES.LocalPhases){
			// 局部相位模式：每个接触骨骼的相位对齐向量（2D向量）
			// 总计：接触骨骼数量 × 2个值（通常为5 × 2 = 10个值）
			float[] alignment = PhaseSeries.GetAlignment();
			part5ExpectedCount = alignment.Length;
			part5Type = "局部相位 (LocalPhases)";
			part5DataArray = alignment;
			NeuralNetwork.Feed(alignment);
		} else if(PhaseSelection == PHASES.DeepPhases){
			// 深度相位模式：多个相位通道的相位对齐特征
			// 总计：Channels(5) × KeyCount(13) × 2个值 = 130个值
			float[] alignment = DeepPhaseSeries.GetAlignment();
			part5ExpectedCount = alignment.Length;
			part5Type = "深度相位 (DeepPhases)";
			part5DataArray = alignment;
			NeuralNetwork.Feed(alignment);
		}
		
		int part5EndIndex = session != null ? session.Pivot : 0;
		if(part5ExpectedCount > 0) {
			LogFeedData(
				"【第五部分】相位对齐特征",
				"float[]",
				part5StartIndex,
				part5EndIndex,
				part5ExpectedCount,
				() => part5DataArray,
				() => $"模式:{part5Type} | Channels:{DeepPhaseSeries.Channels} × KeyCount:{TimeSeries.KeyCount} × 2"
			);
		} else {
			Debug.Log($"[Feed] - 【第五部分】相位对齐特征 | 跳过 (模式: NoPhases)");
		}
		
		// 总结所有输入数据
		int totalInputCount = part5EndIndex - part1StartIndex;
		Debug.Log($"[Feed] ========== 输入完成 ==========");
		Debug.Log($"[Feed] 总输入维度: {totalInputCount} | 各部分: {part1EndIndex-part1StartIndex}+{part2EndIndex-part2StartIndex}+{part3EndIndex-part3StartIndex}+{part4EndIndex-part4StartIndex}+{part5EndIndex-part5StartIndex}");
		if(session != null && session.X != null) {
			Debug.Log($"[Feed] 神经网络输入张量: shape={session.X.shape} | length={session.X.length}");
			// 保存输入数组到文本文件
			SaveInputArrayToFile(session.X.AsFloats());
		}
	}

	/// <summary>
	/// Feed2函数：固定读取一个长度为784的数组，所有元素都是1，然后输入到神经网络
	/// </summary>
	protected void Feed2()
	{
		if(NeuralNetwork.Model == null) { return; }
		
		ONNX.ONNXNetwork.ONNXInference session = (ONNX.ONNXNetwork.ONNXInference)NeuralNetwork.GetSession();
		
		Debug.Log($"[Feed2] ========== 开始输入固定数据 ==========");
		
		// 创建长度为784的数组，所有元素都是1
		float[] fixedArray = new float[784];
		for(int i = 0; i < 784; i++) {
			fixedArray[i] = 1.0f;
		}
		
		Debug.Log($"[Feed2] 创建固定数组: 长度={fixedArray.Length}, 所有元素=1.0");
		
		// 输入数组到神经网络
		NeuralNetwork.Feed(fixedArray);
		
		Debug.Log($"[Feed2] 已输入{fixedArray.Length}个值到神经网络");
		
		// 保存输入数组到文本文件
		SaveInputArrayToFile(fixedArray, "Feed2");
	}

	/// <summary>
	/// 保存输入数组到文本文件
	/// </summary>
	private void SaveInputArrayToFile(float[] array, string prefix = "Feed")
	{
		if(array == null || array.Length == 0) {
			Debug.LogWarning($"[SaveInputArray] 数组为空，无法保存");
			return;
		}
		
		try {
			string directory = Application.persistentDataPath;
			string timestamp = System.DateTime.Now.ToString("yyyyMMdd_HHmmss");
			string filename = $"{prefix}_Input_{timestamp}.txt";
			string filepath = directory + filename;
			
			using(StreamWriter writer = new StreamWriter(filepath)) {
				writer.WriteLine($"# 输入数组 - {prefix}");
				writer.WriteLine($"# 时间: {System.DateTime.Now}");
				writer.WriteLine($"# 数组长度: {array.Length}");
				writer.WriteLine($"# 格式: 每行一个数值");
				writer.WriteLine();
				
				for(int i = 0; i < array.Length; i++) {
					writer.WriteLine($"{array[i]:F8}");
				}
			}
			
			Debug.Log($"[SaveInputArray] 输入数组已保存到: {filepath}");
		} catch(System.Exception e) {
			Debug.LogError($"[SaveInputArray] 保存输入数组失败: {e.Message}");
		}
	}

	/// <summary>
	/// 保存输出数组到文本文件
	/// </summary>
	private void SaveOutputArrayToFile(float[] array)
	{
		if(array == null || array.Length == 0) {
			Debug.LogWarning($"[SaveOutputArray] 数组为空，无法保存");
			return;
		}
		
		try {
			string directory = Application.persistentDataPath;
			string timestamp = System.DateTime.Now.ToString("yyyyMMdd_HHmmss");
			string filename = $"Read_Output_{timestamp}.txt";
			string filepath = directory + filename;
			
			using(StreamWriter writer = new StreamWriter(filepath)) {
				writer.WriteLine($"# 输出数组 - Read");
				writer.WriteLine($"# 时间: {System.DateTime.Now}");
				writer.WriteLine($"# 数组长度: {array.Length}");
				writer.WriteLine($"# 格式: 每行一个数值");
				writer.WriteLine();
				
				for(int i = 0; i < array.Length; i++) {
					writer.WriteLine($"{array[i]:F8}");
				}
			}
			
			Debug.Log($"[SaveOutputArray] 输出数组已保存到: {filepath}");
		} catch(System.Exception e) {
			Debug.LogError($"[SaveOutputArray] 保存输出数组失败: {e.Message}");
		}
	}
		
		//Elapsed Time
		private float GetDeltaTimeOffset() {
			//timeInput = Mathf.Min(remainingTime, 2f)
			float deltaTimeOffset = (Path.TimeInterval - (Path.GetTimestampByControlPoint(NextCP) - Path.GetTimestampByPointIndex(Path.GetPointIndex(RootTimestamp))));
			if (Path.isLooping && NextCP == Path.ControlPoints[0])
            {
				deltaTimeOffset = (Path.TimeInterval - (Path.GetTotalTime() - RootTimestamp));
			}
			return deltaTimeOffset;
		}
		//Remaining time is Path.Timeinterval - GetDeltaTimeOffset();

		private float GetTimeOffsetWeight() {
			float initialTimeOffset = Path.TimeInterval;
			return Mathf.Clamp(GetDeltaTimeOffset() / initialTimeOffset, 0f, 1f);
		}

	/// <summary>
	/// 从神经网络读取输出数据
	/// 输出数据按以下顺序组织：
	/// 1. 当前时刻根预测（根空间和目标空间，共12个值）
	/// 2. 未来时间关键点根轨迹（根空间和目标空间，共72个值）
	/// 3. 当前时刻骨骼姿态预测（根空间和目标空间，骨骼数量 × 24个值）
	/// 4. 接触状态预测（接触骨骼数量个值）
	/// 5. 相位更新（可选，取决于相位模式）
	/// </summary>
	protected override void Read()
	{
		if(NeuralNetwork.Model == null) { return; }

		// 更新过去状态的历史数据
		ContactSeries.Increment(0, TimeSeries.Pivot);
		if(PhaseSelection == PHASES.LocalPhases) PhaseSeries.Increment(0, TimeSeries.Pivot);
		if(PhaseSelection == PHASES.DeepPhases) DeepPhaseSeries.Increment(0, TimeSeries.Pivot);

		Matrix4x4 currentRoot = Actor.GetRoot().GetWorldMatrix();
		Matrix4x4 currentTargetRoot = InputPose.Root;
		
		// 记录输出数据的起始位置
		ONNX.ONNXNetwork.ONNXInference session = (ONNX.ONNXNetwork.ONNXInference)NeuralNetwork.GetSession();
		
		Debug.Log($"[Read] ========== 开始读取输出数据 ==========");
		if(session != null && session.Y != null) {
			Debug.Log($"[Read] 神经网络输出张量: shape={session.Y.shape} | length={session.Y.length}");
		}

		// ========== 第一部分：当前时刻根预测 ==========
		// 读取当前时刻的根位置和速度（根空间和目标空间）
		// 总计：12个值（根空间6个：位置XZ(2) + 方向XZ(2) + 速度XZ(2) + 目标空间6个：位置XZ(2) + 方向XZ(2) + 速度XZ(2)）
		int part1StartIndex = session != null ? session.Pivot : 0;
		int part1ExpectedCount = 12; // 根空间6个 + 目标空间6个
		
		// 收集第一部分的数据用于预览
		List<float> part1Data = new List<float>();
		
		// 1.1 根空间预测（6个值）
		// 预测根位置（XZ平面，2个值）：神经网络预测的下一帧根节点位置，相对于当前根节点
		Vector3 rootPosXZ = NeuralNetwork.ReadXZ();
		part1Data.Add(rootPosXZ.x); part1Data.Add(rootPosXZ.z);
		Vector3 rootDirXZ = NeuralNetwork.ReadXZ();
		part1Data.Add(rootDirXZ.x); part1Data.Add(rootDirXZ.z);
		Matrix4x4 predictedRoot = Matrix4x4.TRS(rootPosXZ.GetRelativePositionFrom(currentRoot), Quaternion.LookRotation(rootDirXZ.normalized.GetRelativeDirectionFrom(currentRoot), Vector3.up), Vector3.one);
		// 预测根速度（XZ平面，2个值）：神经网络预测的下一帧根节点速度，相对于当前根节点
		Vector3 predictedRootVelocity = NeuralNetwork.ReadXZ().GetRelativeDirectionFrom(currentRoot);
		part1Data.Add(predictedRootVelocity.x); part1Data.Add(predictedRootVelocity.z);

		// 1.2 目标空间预测（6个值）
		// 预测目标根位置（XZ平面，2个值）：神经网络预测的下一帧根节点位置，相对于目标根节点空间
		Vector3 targetRootPosXZ = NeuralNetwork.ReadXZ();
		part1Data.Add(targetRootPosXZ.x); part1Data.Add(targetRootPosXZ.z);
		Vector3 targetRootDirXZ = NeuralNetwork.ReadXZ();
		part1Data.Add(targetRootDirXZ.x); part1Data.Add(targetRootDirXZ.z);
		Matrix4x4 predictedTargetRoot = Matrix4x4.TRS(targetRootPosXZ.GetRelativePositionFrom(currentTargetRoot), Quaternion.LookRotation(targetRootDirXZ.normalized.GetRelativeDirectionFrom(currentTargetRoot), Vector3.up), Vector3.one);
		// 预测目标根速度（XZ平面，2个值）：神经网络预测的下一帧根节点速度，相对于目标根节点空间
		Vector3 predictedTargetVelocity = NeuralNetwork.ReadXZ().GetRelativeDirectionFrom(currentTargetRoot);
		part1Data.Add(predictedTargetVelocity.x); part1Data.Add(predictedTargetVelocity.z);

		float timeOffsetWeight = GetTimeOffsetWeight();
		timeOffsetWeight = Mathf.Pow(timeOffsetWeight, 2.0f);
		InBetweeningTime = timeOffsetWeight;

		// 根据时间偏移权重混合根空间和目标空间的预测
		Matrix4x4 root = Utility.Interpolate(
								predictedRoot,
								predictedTargetRoot,
								BlendToTargetSpace ? timeOffsetWeight : 0f
							);
		PredictedRoot = predictedRoot;
		PredictedTargetRoot = predictedTargetRoot;
		RootTrajectoryPrediction[0] = predictedRoot;
		TargetTrajectoryPrediction[0] = predictedTargetRoot;
		
		Vector3 vel = Vector3.Lerp(
								predictedRootVelocity,
								predictedTargetVelocity,
								BlendToTargetSpace ? timeOffsetWeight : 0f
							);
		RootSeries.Transformations[TimeSeries.Pivot] = root;
		RootSeries.Velocities[TimeSeries.Pivot] = vel;
		
		int part1EndIndex = session != null ? session.Pivot : 0;
		LogReadData(
			"【第一部分】当前时刻根预测",
			"Vector2[] (XZ平面)",
			part1StartIndex,
			part1EndIndex,
			part1ExpectedCount,
			() => part1Data.ToArray(),
			() => $"根空间: 位置XZ(2) + 方向XZ(2) + 速度XZ(2) = 6个值 | 目标空间: 位置XZ(2) + 方向XZ(2) + 速度XZ(2) = 6个值 | 总计: 12个值"
		);
		
		if(ModelIncludesStyleLabels){
			//Read Root Style
			// 如果模型包含风格标签，读取风格值（每个风格1个值）
			int styleCount = StyleSeries.Styles.Length;
			int styleStartIndex = session != null ? session.Pivot : 0;
			List<float> styleData = new List<float>();
			for(int j=0; j<StyleSeries.Styles.Length; j++) {
				float styleValue = NeuralNetwork.Read(0f, 1f);
				styleData.Add(styleValue);
				StyleSeries.Values[TimeSeries.Pivot][j] = Mathf.Lerp(
					StyleSeries.Values[TimeSeries.Pivot][j], 
					styleValue, 
					TrajectoryCorrection
				);
			}
			int styleEndIndex = session != null ? session.Pivot : 0;
			LogReadData(
				"【第一部分.额外】根风格值",
				"float[]",
				styleStartIndex,
				styleEndIndex,
				styleCount,
				() => styleData.ToArray(),
				() => $"风格数量: {styleCount} | 每个风格1个值，范围0-1"
			);
		}

		// ========== 第二部分：未来时间关键点根轨迹 ==========
		// 读取未来时间关键点的根轨迹预测（根空间和目标空间）
		// 总计：72个值（根空间36个 + 目标空间36个）
		int part2StartIndex = session != null ? session.Pivot : 0;
		int part2ExpectedCount = TimeSeries.FutureKeys * 6 * 2; // 6个未来关键点 × 6个值(位置+方向+速度) × 2个空间(根空间+目标空间) = 72个值
		
		// 收集第二部分的数据用于预览
		List<float> part2Data = new List<float>();
		
		// 2.1 根空间未来轨迹（36个值）
		// 对于每个未来关键点（6个），读取位置、方向、速度（各2个值，XZ平面）
		int loopIndex = 0;
		Vector3[] rootKeyPositions = new Vector3[TimeSeries.FutureKeys];
		Vector3[] rootKeyDirections = new Vector3[TimeSeries.FutureKeys];
		Vector3[] rootKeyVelocities = new Vector3[TimeSeries.FutureKeys];

		for (int i = TimeSeries.PivotKey + 1; i < TimeSeries.KeyCount; i++)
		{
			int index = TimeSeries.GetKey(i).Index;

			// 未来根位置（XZ平面，2个值）：该未来时刻的根节点位置预测
			Vector3 posXZ = NeuralNetwork.ReadXZ();
			rootKeyPositions[loopIndex] = posXZ.GetRelativePositionFrom(root);
			part2Data.Add(posXZ.x); part2Data.Add(posXZ.z);
			// 未来根方向（XZ平面，2个值）：该未来时刻的根节点方向预测（归一化）
			Vector3 dirXZ = NeuralNetwork.ReadXZ();
			rootKeyDirections[loopIndex] = dirXZ.normalized.GetRelativeDirectionFrom(root);
			part2Data.Add(dirXZ.x); part2Data.Add(dirXZ.z);
			// 未来根速度（XZ平面，2个值）：该未来时刻的根节点速度预测
			Vector3 velXZ = NeuralNetwork.ReadXZ();
			rootKeyVelocities[loopIndex] = velXZ.GetRelativeDirectionFrom(root);
			part2Data.Add(velXZ.x); part2Data.Add(velXZ.z);
			
			RootTrajectoryPrediction[loopIndex+1] = Matrix4x4.TRS(rootKeyPositions[loopIndex], Quaternion.LookRotation(rootKeyDirections[loopIndex], Vector3.up), Vector3.one);

			loopIndex++;
		}
		int part2aEndIndex = session != null ? session.Pivot : 0;
		LogReadData(
			"【第二部分.1】根空间未来轨迹",
			"Vector2[] (XZ平面)",
			part2StartIndex,
			part2aEndIndex,
			TimeSeries.FutureKeys * 6,
			() => part2Data.ToArray(),
			() => $"{TimeSeries.FutureKeys}个未来关键点 × [位置XZ(2) + 方向XZ(2) + 速度XZ(2)] = {TimeSeries.FutureKeys * 6}个值"
		);

		// 2.2 目标空间未来轨迹（36个值）
		// 对于每个未来关键点（6个），读取目标空间中的位置、方向、速度（各2个值，XZ平面）
		int part2bStartIndex = session != null ? session.Pivot : 0;
		List<float> part2bData = new List<float>();
		loopIndex = 0;
		
		for (int i = TimeSeries.PivotKey + 1; i < TimeSeries.KeyCount; i++) 
		{
			int index = TimeSeries.GetKey(i).Index;

			// 未来目标根位置（XZ平面，2个值）：该未来时刻在目标空间中的根节点位置预测
			Vector3 targetPosXZ = NeuralNetwork.ReadXZ();
			Vector3 targetPosition = targetPosXZ.GetRelativePositionFrom(currentTargetRoot);
			part2bData.Add(targetPosXZ.x); part2bData.Add(targetPosXZ.z);
			// 未来目标根方向（XZ平面，2个值）：该未来时刻在目标空间中的根节点方向预测
			Vector3 targetDirXZ = NeuralNetwork.ReadXZ();
			Vector3 targetDirection = targetDirXZ.normalized.GetRelativeDirectionFrom(currentTargetRoot);
			part2bData.Add(targetDirXZ.x); part2bData.Add(targetDirXZ.z);
			// 未来目标根速度（XZ平面，2个值）：该未来时刻在目标空间中的根节点速度预测
			Vector3 targetVelXZ = NeuralNetwork.ReadXZ();
			Vector3 targetVelocity = targetVelXZ.GetRelativeDirectionFrom(currentTargetRoot);
			part2bData.Add(targetVelXZ.x); part2bData.Add(targetVelXZ.z);

			TargetTrajectoryPrediction[loopIndex+1] = Matrix4x4.TRS(targetPosition, Quaternion.LookRotation(targetDirection, Vector3.up), Vector3.one);

			// 根据时间偏移权重混合根空间和目标空间的预测
			float weight = BlendToTargetSpace ? timeOffsetWeight : 0f;

			Vector3 position = Utility.Interpolate(rootKeyPositions[loopIndex], targetPosition, weight);
			Vector3 direction = Vector3.Slerp(rootKeyDirections[loopIndex], targetDirection, weight).normalized;
			Vector3 velocity = Vector3.Lerp(rootKeyVelocities[loopIndex], targetVelocity, weight); 

			Matrix4x4 m = Matrix4x4.TRS(position, Quaternion.LookRotation(direction, Vector3.up), Vector3.one);
			// 使用轨迹修正参数平滑更新根轨迹
			RootSeries.Transformations[index] = Utility.Interpolate(RootSeries.Transformations[index], m, TrajectoryCorrection);
			RootSeries.Velocities[index] = Vector3.Lerp(RootSeries.Velocities[index], velocity, TrajectoryCorrection);
			
			if(ModelIncludesStyleLabels) {
				//Styles
				// 如果模型包含风格标签，读取每个未来关键点的风格值
				for(int j=0; j<StyleSeries.Styles.Length; j++) {
					StyleSeries.Values[index][j] = Mathf.Lerp(StyleSeries.Values[index][j], NeuralNetwork.Read(0f, 1f), TrajectoryCorrection);
				} 
			}
			loopIndex++;
		}
		int part2bEndIndex = session != null ? session.Pivot : 0;
		LogReadData(
			"【第二部分.2】目标空间未来轨迹",
			"Vector2[] (XZ平面)",
			part2bStartIndex,
			part2bEndIndex,
			TimeSeries.FutureKeys * 6,
			() => part2bData.ToArray(),
			() => $"{TimeSeries.FutureKeys}个未来关键点 × [位置XZ(2) + 方向XZ(2) + 速度XZ(2)] = {TimeSeries.FutureKeys * 6}个值"
		);
		
		int part2ActualCount = part2bEndIndex - part2StartIndex;
		LogReadData(
			"【第二部分】未来时间关键点根轨迹",
			"Vector2[] (XZ平面)",
			part2StartIndex,
			part2bEndIndex,
			part2ExpectedCount,
			null,
			() => $"根空间({TimeSeries.FutureKeys * 6}个值) + 目标空间({TimeSeries.FutureKeys * 6}个值) = {part2ExpectedCount}个值"
		);

		// ========== 第三部分：当前时刻骨骼姿态预测 ==========
		// 读取当前时刻的骨骼姿态预测（根空间和目标空间）
		// 总计：骨骼数量 × 24个值（根空间12个 + 目标空间12个）
		int part3StartIndex = session != null ? session.Pivot : 0;
		int part3ExpectedCount = Actor.Bones.Length * 24; // 骨骼数量 × 24个值（根空间12个 + 目标空间12个）
		
		// 收集第三部分的数据用于预览
		List<float> part3Data = new List<float>();
		
		// 3.1 根空间骨骼预测（骨骼数量 × 12个值）
		// 对于每个骨骼，读取位置、前向方向、上向方向、速度（各3个值）
		Vector3[] positions = new Vector3[Actor.Bones.Length];
		Vector3[] forwards = new Vector3[Actor.Bones.Length];
		Vector3[] upwards = new Vector3[Actor.Bones.Length];
		Vector3[] velocities = new Vector3[Actor.Bones.Length];

		for (int i = 0; i < Actor.Bones.Length; i++)
		{
			// 预测骨骼位置（3个值：x, y, z）：神经网络预测的下一帧骨骼位置，相对于根节点
			Vector3 pos = NeuralNetwork.ReadVector3();
			Vector3 position = pos.GetRelativePositionFrom(root);
			part3Data.Add(pos.x); part3Data.Add(pos.y); part3Data.Add(pos.z);
			// 预测骨骼前向方向（3个值：x, y, z）：神经网络预测的下一帧骨骼前向方向（归一化）
			Vector3 fwd = NeuralNetwork.ReadVector3();
			Vector3 forward = fwd.normalized.GetRelativeDirectionFrom(root);
			part3Data.Add(fwd.x); part3Data.Add(fwd.y); part3Data.Add(fwd.z);
			// 预测骨骼上向方向（3个值：x, y, z）：神经网络预测的下一帧骨骼上向方向（归一化）
			Vector3 up = NeuralNetwork.ReadVector3();
			Vector3 upward = up.normalized.GetRelativeDirectionFrom(root);
			part3Data.Add(up.x); part3Data.Add(up.y); part3Data.Add(up.z);
			// 预测骨骼速度（3个值：x, y, z）：神经网络预测的下一帧骨骼速度
			Vector3 velx = NeuralNetwork.ReadVector3();
			Vector3 velocity = velx.GetRelativeDirectionFrom(root);
			part3Data.Add(velx.x); part3Data.Add(velx.y); part3Data.Add(velx.z);

			RootPosePrediction[i] = Matrix4x4.TRS(position, Quaternion.LookRotation(forward, upward), Vector3.one); 

			velocities[i] = velocity;
			if(BlendToTargetSpace) {
				positions[i] = position;
			} else {
				positions[i] = Vector3.Lerp(Actor.Bones[i].GetTransform().position + velocities[i] / Framerate, position, 0.5f);
			}
			forwards[i] = forward;
			upwards[i] = upward;
		}
		int part3aEndIndex = session != null ? session.Pivot : 0;
		LogReadData(
			"【第三部分.1】根空间骨骼预测",
			"Vector3[]",
			part3StartIndex,
			part3aEndIndex,
			Actor.Bones.Length * 12,
			() => part3Data.ToArray(),
			() => $"{Actor.Bones.Length}个骨骼 × [位置(3) + 前向(3) + 上向(3) + 速度(3)] = {Actor.Bones.Length * 12}个值"
		);

		// 3.2 目标空间骨骼预测（骨骼数量 × 12个值）
		// 对于每个骨骼，读取目标空间中的位置、前向方向、上向方向、速度（各3个值）
		int part3bStartIndex = session != null ? session.Pivot : 0;
		List<float> part3bData = new List<float>();
		//Blend root and target space
		for (int i = 0; i < Actor.Bones.Length; i++)
		{
			Matrix4x4 targetMatrix = Matrix4x4.TRS(InputPose.Transformations[i].GetPosition(), currentTargetRoot.GetRotation(), Vector3.one);

			// 预测目标骨骼位置（3个值：x, y, z）：神经网络预测的下一帧骨骼位置，相对于目标空间
			Vector3 targetPos = NeuralNetwork.ReadVector3();
			Vector3 targetRootPosition = targetPos.GetRelativePositionFrom(targetMatrix);
			part3bData.Add(targetPos.x); part3bData.Add(targetPos.y); part3bData.Add(targetPos.z);
			// 预测目标骨骼前向方向（3个值：x, y, z）：神经网络预测的下一帧骨骼前向方向，在目标空间中
			Vector3 targetFwd = NeuralNetwork.ReadVector3();
			Vector3 targetRootForward = targetFwd.normalized.GetRelativeDirectionFrom(targetMatrix);
			part3bData.Add(targetFwd.x); part3bData.Add(targetFwd.y); part3bData.Add(targetFwd.z);
			// 预测目标骨骼上向方向（3个值：x, y, z）：神经网络预测的下一帧骨骼上向方向，在目标空间中
			Vector3 targetUp = NeuralNetwork.ReadVector3();
			Vector3 targetRootUpward = targetUp.normalized.GetRelativeDirectionFrom(targetMatrix);
			part3bData.Add(targetUp.x); part3bData.Add(targetUp.y); part3bData.Add(targetUp.z);
			// 预测目标骨骼速度（3个值：x, y, z）：神经网络预测的下一帧骨骼速度，在目标空间中
			Vector3 targetVel = NeuralNetwork.ReadVector3();
			Vector3 targetRootVelocity = targetVel.GetRelativeDirectionFrom(targetMatrix);
			part3bData.Add(targetVel.x); part3bData.Add(targetVel.y); part3bData.Add(targetVel.z);

			TargetPosePrediction[i] = Matrix4x4.TRS(targetRootPosition, Quaternion.LookRotation(targetRootForward, targetRootUpward), Vector3.one); 

			// 根据时间偏移权重混合根空间和目标空间的预测
			Vector3 position = Vector3.Lerp(positions[i], targetRootPosition, timeOffsetWeight);

			if(BlendToTargetSpace) {
				//Dont blend dog tail
				if(Authoring.Topology == TOPOLOGY.Quadruped && i>22){
					positions[i] = Vector3.Lerp(Actor.Bones[i].GetTransform().position + velocities[i] / Framerate, position, 0.5f);
					continue;
				}

				velocities[i] = Vector3.Lerp(velocities[i], targetRootVelocity, timeOffsetWeight);
				positions[i] = Vector3.Lerp(Actor.Bones[i].GetTransform().position + velocities[i] / Framerate, position, 0.5f);
				forwards[i] = Vector3.Slerp(forwards[i], targetRootForward, timeOffsetWeight);
				upwards[i] = Vector3.Slerp(upwards[i], targetRootUpward, timeOffsetWeight);
			}
		}
		int part3bEndIndex = session != null ? session.Pivot : 0;
		LogReadData(
			"【第三部分.2】目标空间骨骼预测",
			"Vector3[]",
			part3bStartIndex,
			part3bEndIndex,
			Actor.Bones.Length * 12,
			() => part3bData.ToArray(),
			() => $"{Actor.Bones.Length}个骨骼 × [位置(3) + 前向(3) + 上向(3) + 速度(3)] = {Actor.Bones.Length * 12}个值"
		);
		
		int part3ActualCount = part3bEndIndex - part3StartIndex;
		LogReadData(
			"【第三部分】当前时刻骨骼姿态预测",
			"Vector3[]",
			part3StartIndex,
			part3bEndIndex,
			part3ExpectedCount,
			null,
			() => $"根空间({Actor.Bones.Length * 12}个值) + 目标空间({Actor.Bones.Length * 12}个值) = {part3ExpectedCount}个值"
		);

		// ========== 第四部分：接触状态预测 ==========
		// 读取神经网络预测的下一帧每个接触骨骼的接触强度
		// 总计：接触骨骼数量个值（通常为5个值）
		int part4StartIndex = session != null ? session.Pivot : 0;
		int part4ExpectedCount = ContactSeries.Bones.Length;
		
		//Update Contacts
		float[] contacts = NeuralNetwork.Read(ContactSeries.Bones.Length, 0f, 1f);
		for (int i = 0; i < ContactSeries.Bones.Length; i++)
		{
			// 接触值范围：0-1，通过SmoothStep函数进行平滑处理
			ContactSeries.Values[TimeSeries.Pivot][i] = contacts[i].SmoothStep(ContactPower, BoneContactThreshold);
		}
		int part4EndIndex = session != null ? session.Pivot : 0;
		LogReadData(
			"【第四部分】接触状态预测",
			"float[]",
			part4StartIndex,
			part4EndIndex,
			part4ExpectedCount,
			() => contacts,
			() => $"接触骨骼数量: {ContactSeries.Bones.Length} | 范围: 0-1 | 后处理: SmoothStep(ContactPower={ContactPower}, Threshold={BoneContactThreshold})"
		);

		// ========== 第五部分：相位更新（可选） ==========
		// 根据相位选择模式，读取不同的相位更新数据
		int part5StartIndex = session != null ? session.Pivot : 0;
		int part5ExpectedCount = 0;
		string part5Type = "无";
		float[] part5DataArray = null;
		
		//Update Phases
		if(PhaseSelection == PHASES.LocalPhases) {	
			// 局部相位模式：对于每个时间关键点（从当前到未来，共7个）和每个接触骨骼，读取相位更新
			// 总计：7个关键点 × 5个接触骨骼 × 4个值 = 140个值
			part5ExpectedCount = (TimeSeries.KeyCount - TimeSeries.PivotKey) * PhaseSeries.Bones.Length * 4;
			part5Type = "局部相位 (LocalPhases)";
			
			List<float> part5Data = new List<float>();
			for (int i = TimeSeries.PivotKey; i < TimeSeries.KeyCount; i++)
			{
				int index = TimeSeries.GetKey(i).Index;
				float stability = 1f;
				for (int b = 0; b < PhaseSeries.Bones.Length; b++)
				{
					// 相位更新向量（2个值：x, y）：相位状态的更新量
					Vector2 update = NeuralNetwork.ReadVector2();
					part5Data.Add(update.x); part5Data.Add(update.y);
					// 相位状态向量（2个值：x, y）：新的相位状态
					Vector2 state = NeuralNetwork.ReadVector2();
					part5Data.Add(state.x); part5Data.Add(state.y);
					float phase = Utility.PhaseValue(
						Vector2.Lerp(
							Utility.PhaseVector(Mathf.Repeat(PhaseSeries.Phases[index][b] + Utility.PhaseValue(update), 1f)),
							Utility.PhaseVector(Mathf.Repeat(PhaseSeries.Phases[index][b] + Utility.SignedPhaseUpdate(PhaseSeries.Phases[index][b], Utility.PhaseValue(state)), 1f)),
							stability).normalized
						);
					PhaseSeries.Amplitudes[index][b] = update.magnitude;
					PhaseSeries.Phases[index][b] = phase;
				}
			}
			part5DataArray = part5Data.ToArray();
		} else if(PhaseSelection == PHASES.DeepPhases) {
			// 深度相位模式：读取相位更新数据
			// 总计：(1+FutureKeys) × Channels × 4个值 = (1+6) × 5 × 4 = 140个值
			// 每个更新包含4个值：相位向量x、相位向量y、振幅、频率
			part5ExpectedCount = (1 + DeepPhaseSeries.FutureKeys) * DeepPhaseSeries.Channels * 4;
			part5Type = "深度相位 (DeepPhases)";
			part5DataArray = NeuralNetwork.Read((1+DeepPhaseSeries.FutureKeys) * DeepPhaseSeries.Channels * 4);
			DeepPhaseSeries.UpdateAlignment(part5DataArray, 0.5f, 1f/Framerate);
		}
		
		int part5EndIndex = session != null ? session.Pivot : 0;
		if(part5ExpectedCount > 0) {
			LogReadData(
				"【第五部分】相位更新",
				part5Type.Contains("LocalPhases") ? "Vector2[]" : "float[]",
				part5StartIndex,
				part5EndIndex,
				part5ExpectedCount,
				() => part5DataArray,
				() => $"模式: {part5Type} | {(part5Type.Contains("LocalPhases") ? $"关键点: {TimeSeries.KeyCount - TimeSeries.PivotKey} × 骨骼: {PhaseSeries.Bones.Length} × 4" : $"关键点: {1 + DeepPhaseSeries.FutureKeys} × Channels: {DeepPhaseSeries.Channels} × 4")}"
			);
		} else {
			Debug.Log($"[Read] - 【第五部分】相位更新 | 跳过 (模式: NoPhases)");
		}
		
		// 总结所有输出数据
		int totalOutputCount = part5EndIndex - part1StartIndex;
		Debug.Log($"[Read] ========== 输出完成 ==========");
		Debug.Log($"[Read] 总输出维度: {totalOutputCount} | 各部分: {part1EndIndex-part1StartIndex}+{part2bEndIndex-part2StartIndex}+{part3bEndIndex-part3StartIndex}+{part4EndIndex-part4StartIndex}+{part5EndIndex-part5StartIndex}");
		if(session != null && session.Y != null) {
			Debug.Log($"[Read] 神经网络输出张量: shape={session.Y.shape} | length={session.Y.length}");
			// 保存输出数组到文本文件
			SaveOutputArrayToFile(session.Y.AsFloats());
		}
			//Interpolate Timeseries
			RootSeries.Interpolate(TimeSeries.Pivot, TimeSeries.Samples.Length);
			if(PhaseSelection == PHASES.LocalPhases) PhaseSeries.Interpolate(TimeSeries.Pivot, TimeSeries.Samples.Length);
			if(PhaseSelection == PHASES.DeepPhases) DeepPhaseSeries.Interpolate(TimeSeries.Pivot, TimeSeries.Samples.Length);
			
			//Assign Posture
			transform.position = RootSeries.GetPosition(TimeSeries.Pivot);
			transform.rotation = RootSeries.GetRotation(TimeSeries.Pivot);

			for (int i = 0; i < Actor.Bones.Length; i++)
			{
				Actor.Bones[i].SetVelocity(velocities[i]);
				Actor.Bones[i].GetTransform().position = positions[i];
				Actor.Bones[i].GetTransform().rotation = Quaternion.LookRotation(forwards[i], upwards[i]);
			}

			//Correct Twist
			Actor.RestoreAlignment();

			if(Authoring.Topology == TOPOLOGY.Biped) {
				float[] bodyContacts = new float[3] {
					ContactSeries.Values[TimeSeries.Pivot][0], //Hips
					ContactSeries.Values[TimeSeries.Pivot][1], //LeftHand
					ContactSeries.Values[TimeSeries.Pivot][2]  //RightHand
				};

				//ArrayExtensions.Append(ref bodyContacts, ContactSeries.Values[TimeSeries.Pivot][4]);
				ProcessFootIKBiped(LeftFootIK, ContactSeries.Values[TimeSeries.Pivot][3], bodyContacts);
				//bodyContacts[3] = ContactSeries.Values[TimeSeries.Pivot][3];
				ProcessFootIKBiped(RightFootIK, ContactSeries.Values[TimeSeries.Pivot][4], bodyContacts);
			}

			if(Authoring.Topology == TOPOLOGY.Quadruped) {
			//Process Contact States
				ProcessFootIKQuadruped(LeftHandIK, ContactSeries.Values[TimeSeries.Pivot][0]);
				ProcessFootIKQuadruped(RightHandIK, ContactSeries.Values[TimeSeries.Pivot][1]);
				ProcessFootIKQuadruped(LeftFootIK, ContactSeries.Values[TimeSeries.Pivot][2]);
				ProcessFootIKQuadruped(RightFootIK, ContactSeries.Values[TimeSeries.Pivot][3]);
			}

			if(PhaseSelection != PHASES.NoPhases && DrawGating) {
				GatingHistory.Add(NeuralNetwork.GetOutput("G").AsFloats());
				if(GatingHistory.Count > 100) {
					GatingHistory.RemoveAt(0);
				}
			}
		}

		private void ProcessFootIKBiped(IK ik, float contact, float[] values)
		{
			if(!Postprocessing) {
                return;
            }
			float weight = contact;
			
			ik.Activation = UltimateIK.ACTIVATION.Constant;
			ik.Objectives.First().SetTarget(Vector3.Lerp(ik.Objectives[0].TargetPosition, ik.Joints.Last().Transform.position, 1f - weight));

			//ik.Objectives.First().SetTarget(Quaternion.Slerp(ik.Objectives[0].TargetRotation, ik.Bones.Last().Transform.rotation, 1f-contact));

			ik.Objectives.First().SetTarget(ik.Joints.Last().Transform.rotation);

			ik.Iterations = 50;
			ik.Solve();
		}

		private void ProcessFootIKQuadruped(IK ik, float contact)
		{
            if(!Postprocessing) {
                return;
            }
            ik.Activation = UltimateIK.ACTIVATION.Linear;
            for(int i=0; i<ik.Objectives.Length; i++) {
                ik.Objectives[i].SetTarget(Vector3.Lerp(ik.Objectives[i].TargetPosition, ik.Joints[ik.Objectives[i].Joint].Transform.position, 1f-contact));
                ik.Objectives[i].SetTarget(ik.Joints[ik.Objectives[i].Joint].Transform.rotation);
            }
            ik.Iterations = 25;
            ik.Solve();
		}

		private UltiDraw.GUIRect BlendingRect = new UltiDraw.GUIRect(0.5f, 0.8f, 0.2f, 0.015f);
		private Color ColorRootPrediction = UltiDraw.DarkBlue.Darken(0.5f);
		private Color ColorTargetPrediction = UltiDraw.DarkRed;
		protected override void OnGUIDerived()
		{
			ContactSeries.DrawGUI = DrawGUI;
			StyleSeries.DrawGUI = DrawGUI;
			if(PhaseSelection == PHASES.LocalPhases) PhaseSeries.DrawGUI = DrawGUI;
			if(PhaseSelection == PHASES.DeepPhases) DeepPhaseSeries.DrawGUI = DrawGUI;	

			ContactSeries.GUI(GetCamera());
			StyleSeries.GUI(GetCamera());
			if(PhaseSelection == PHASES.LocalPhases) PhaseSeries.GUI(GetCamera());
			if(PhaseSelection == PHASES.DeepPhases) DeepPhaseSeries.GUI(GetCamera());

			if(ShowBiDirectional) {
				UltiDraw.Begin(GetCamera());
				UltiDraw.OnGUILabel(BlendingRect.GetCenter() + new Vector2(0f, 0.03f), BlendingRect.GetSize(), 0.0175f, "Blending", UltiDraw.Black);
				UltiDraw.OnGUILabel(new Vector2(BlendingRect.X-0.15f, BlendingRect.Y + 0.1075f) + new Vector2(0f, 0.07f), BlendingRect.GetSize(), 0.0175f, "Time Deltas", UltiDraw.Black);
				UltiDraw.End();
			}
			UltiDraw.Begin(GetCamera());
			UltiDraw.OnGUILabel(BlendingRect.GetCenter(), BlendingRect.GetSize(), 0.0175f, (Authoring.Path.TimeInterval - GetDeltaTimeOffset()).ToString("F1") + "s", UltiDraw.White);
			UltiDraw.End();
/* 			UltiDraw.GUIRect Rect = new UltiDraw.GUIRect(0.5f, 0.75f, 0.5f, 0.2f);
			float size = 0.05f;
			UltiDraw.Begin();
			UltiDraw.OnGUILabel(new Vector2(Rect.X - 0.5f * Rect.W, Rect.Y - 0.5f*Rect.H - size), Rect.GetSize(), size/2f, "PE: " + Utility.Round(PEValues.ToArray().Mean(), 4).ToString(), UltiDraw.Red);
			UltiDraw.OnGUILabel(new Vector2(Rect.X, Rect.Y - 0.5f*Rect.H - size), Rect.GetSize(), size/2f, "" + PEValues.Count + " Deviation: " + Utility.Round(DeviationValues.ToArray().Mean(), 4).ToString(), UltiDraw.Red);
			UltiDraw.OnGUILabel(new Vector2(Rect.X + 0.5f * Rect.W, Rect.Y - 0.5f*Rect.H - size), Rect.GetSize(), size/2f, "RE: " + Utility.Round(REValues.ToArray().Mean(), 2).ToString(), UltiDraw.Red);
			UltiDraw.End(); */
		}

		protected override void OnRenderObjectDerived()
		{	
			if(DrawDebug){
				Actor.Draw(InputPose.Transformations, UltiDraw.Purple, Actor.JointColor, Actor.DRAW.Skeleton);
				UltiDraw.Begin();
				UltiDraw.DrawSphere(InputPose.Root.GetPosition(), Quaternion.identity, 0.2f, UltiDraw.Purple);
	/* 			for(int i=0; i<InputPose.BoneVelocities.Length; i++) {
					UltiDraw.DrawArrow(
						InputPose.Transformations[i].GetPosition(),
						InputPose.Transformations[i].GetPosition() + InputPose.BoneVelocities[i] * 0.2f,
						0.75f,
						0.0075f,
						0.05f,
						UltiDraw.Orange.Opacity(0.5f)
					);
				} */

				UltiDraw.DrawLine(Actor.GetRoot().GetWorldMatrix().GetPosition(), Path.GetClosestPositionOnPath(Actor.GetRoot().GetWorldMatrix().GetPosition()), UltiDraw.Black);
				UltiDraw.End();
			}

			if(ShowBiDirectional) {
				UltiDraw.Begin();
				// UltiDraw.DrawSphere(RootSeries.GetPosition(TimeSeries.Pivot), Quaternion.identity, 0.2f, Color.black);
				UltiDraw.DrawCircle(PredictedRoot.GetPosition(), 0.125f, ColorRootPrediction);
				UltiDraw.DrawCircle(PredictedTargetRoot.GetPosition(), 0.125f, ColorTargetPrediction);

				for(int i=0; i<RootTrajectoryPrediction.Length; i++) {
					UltiDraw.DrawCircle(RootTrajectoryPrediction[i].GetPosition(), 0.05f, ColorRootPrediction);
					UltiDraw.DrawArrow(RootTrajectoryPrediction[i].GetPosition(), RootTrajectoryPrediction[i].GetPosition() + 0.1f*RootTrajectoryPrediction[i].GetForward(), 0f, 0f, 0.025f, ColorRootPrediction.Lighten(0.5f));
					if(i<RootTrajectoryPrediction.Length-1) {
						UltiDraw.DrawLine(RootTrajectoryPrediction[i].GetPosition(), RootTrajectoryPrediction[i+1].GetPosition(), UltiDraw.Black);
					}
				}
				for(int i=0; i<TargetTrajectoryPrediction.Length; i++) {
					UltiDraw.DrawCircle(TargetTrajectoryPrediction[i].GetPosition(), 0.05f, ColorTargetPrediction);
					UltiDraw.DrawArrow(TargetTrajectoryPrediction[i].GetPosition(), TargetTrajectoryPrediction[i].GetPosition() + 0.1f*TargetTrajectoryPrediction[i].GetForward(), 0f, 0f, 0.025f, ColorTargetPrediction.Darken(0.5f));
					if(i<TargetTrajectoryPrediction.Length-1) {
						UltiDraw.DrawLine(TargetTrajectoryPrediction[i].GetPosition(), TargetTrajectoryPrediction[i+1].GetPosition(), UltiDraw.Black);
					}
				} 

				UltiDraw.PlotHorizontalBar(new Vector2(BlendingRect.X, BlendingRect.Y), new Vector2(BlendingRect.W, BlendingRect.H), InBetweeningTime, fillColor: ColorRootPrediction.Lerp(ColorTargetPrediction, InBetweeningTime));
				UltiDraw.PlotFunction(new Vector2(BlendingRect.X-0.15f, BlendingRect.Y + 0.1075f), new Vector2(0.2f, 0.1f), TimeDeltas, yMin: -TimeSeries.PastWindow, yMax: Path.TimeInterval + TimeSeries.FutureWindow, thickness: 0.002f, lineColor: ColorRootPrediction.Lerp(ColorTargetPrediction, -TimeDeltas.Min()));
				UltiDraw.End();

				Actor.Draw(RootPosePrediction, ColorRootPrediction, ColorRootPrediction, Actor.DRAW.Skeleton);
				Actor.Draw(TargetPosePrediction, ColorTargetPrediction, ColorTargetPrediction, Actor.DRAW.Skeleton);
			}
			if(DrawGating && PhaseSelection != PHASES.NoPhases) {
				UltiDraw.Begin();
				UltiDraw.GUIRect GatingWindow = new UltiDraw.GUIRect(0.1f, 0.8f, 0.125f, 0.125f);
				UltiDraw.DrawInterpolationSpace(GatingWindow, GatingHistory);
				UltiDraw.End();
			}
			RootSeries.DrawScene = DrawDebug;
			ContactSeries.DrawScene = DrawDebug;
			StyleSeries.DrawScene = DrawDebug;
			if(PhaseSelection == PHASES.LocalPhases) PhaseSeries.DrawScene = DrawDebug;
			if(PhaseSelection == PHASES.DeepPhases) DeepPhaseSeries.DrawScene = DrawDebug;
			Authoring.DrawScene = DrawDebug;
			RootSeries.Draw(GetCamera());
			ContactSeries.Draw(GetCamera());
			StyleSeries.Draw(GetCamera());
			if(PhaseSelection == PHASES.LocalPhases) PhaseSeries.Draw(GetCamera());
			if(PhaseSelection == PHASES.DeepPhases) DeepPhaseSeries.Draw(GetCamera());
			Authoring.Draw(GetCamera());
		}

		public class InputPoseData
		{
			public Matrix4x4[] Transformations;
			public Matrix4x4 Root;
			public Vector3[] BoneVelocities;

			public InputPoseData(Matrix4x4[] transformations, Matrix4x4 root, Vector3[] velocities){
				SetTransformations(transformations);
				Root = root;
				SetVelocities(velocities);
			}

			public void SetTransformations(Matrix4x4[] transformations){
				Transformations = new Matrix4x4[transformations.Length];
				for(int i = 0; i<transformations.Length; i++ ){
					Transformations[i] = Matrix4x4.TRS(transformations[i].GetPosition(), transformations[i].GetRotation(), transformations[i].GetScale());
				}
			}
			public void SetVelocities(Vector3[] velocities){
				BoneVelocities = new Vector3[velocities.Length];
				for(int i = 0; i<BoneVelocities.Length; i++ ){
					BoneVelocities[i] = new Vector3(velocities[i].x, velocities[i].y, velocities[i].z);
				}
			}
		}
		public ContactSeries GetContactSeries() {
			return ContactSeries;
		}
		public float GetRootTimestamp(){
			return RootTimestamp;
		}
		
/* 		void LateUpdate(){
			float deviation = Vector3.Distance(Actor.GetRoot().GetWorldMatrix().GetPosition(), Path.GetClosestPositionOnPath(Actor.GetRoot().GetWorldMatrix().GetPosition()));

			DeviationValues.Add(deviation);
		} */
	}
}