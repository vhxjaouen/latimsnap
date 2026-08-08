#include "RegistrationModel.h"
#include "IRISApplication.h"
#include "GenericImageData.h"
#include "IRISImageData.h"
#include "GlobalUIModel.h"
#include "SystemInterface.h"
#include "HistoryManager.h"
#include "itkQuaternionRigidTransform.h"
#include "itkTransformFileWriter.h"
#include "itkTransformFileReader.h"
#include "itkTransformFactory.h"
#include "AffineTransformHelper.h"
#include "ImageFunctions.h"
#include "itkEuler3DTransform.h"
#include "vnl/algo/vnl_svd.h"
#include "itkImageAlgorithm.h"
#include "itkImageFileWriter.h"
#include "DisplayMappingPolicy.h"
#include "MultiChannelDisplayMode.h"
#include "IRISException.h"

#include "OptimizationProgressRenderer.h"


const unsigned long RegistrationModel::NOID = (unsigned long)(-1);

RegistrationModel::RegistrationModel()
{
  m_MovingLayerModel = wrapGetterSetterPairAsProperty(
        this,
        &Self::GetMovingLayerValueAndRange,
        &Self::SetMovingLayerValue);

  m_InteractiveToolModel = wrapGetterSetterPairAsProperty(
        this,
        &Self::GetInteractiveToolValue,
        &Self::SetInteractiveToolValue);

  m_EulerAnglesModel = wrapGetterSetterPairAsProperty(
        this,
        &Self::GetEulerAnglesValueAndRange,
        &Self::SetEulerAnglesValue);

  m_TranslationModel = wrapGetterSetterPairAsProperty(
        this,
        &Self::GetTranslationValueAndRange,
        &Self::SetTranslationValue);

  m_ScalingModel = wrapGetterSetterPairAsProperty(
        this,
        &Self::GetScalingValueAndRange,
        &Self::SetScalingValue);

  m_FlipModel = wrapGetterSetterPairAsProperty(
        this,
        &Self::GetFlipValue,
        &Self::SetFlipValue);

  m_LogScalingModel = wrapGetterSetterPairAsProperty(
        this,
        &Self::GetLogScalingValueAndRange,
        &Self::SetLogScalingValue);

  m_RotationCenter.Fill(0.0);

  // Set up the automatic registration parameters

  // Registration mode
  // TODO: add the other modes
  m_TransformationModel = NewSimpleConcreteProperty(RIGID);

  // Registration metric
  m_SimilarityMetricModel = NewSimpleConcreteProperty(NMI);

  // Deformable registration parameters
  m_DeformationIterationsModel = NewRangedConcreteProperty(100, 1, 2000, 50);
  m_DeformationSigmaPreModel = NewRangedConcreteProperty(1.732, 0.0, 20.0, 0.1);
  m_DeformationSigmaPostModel = NewRangedConcreteProperty(0.707, 0.0, 10.0, 0.1);
  m_DeformationSigmaUnitsModel = NewSimpleConcreteProperty(VOXEL_UNITS);
  m_DeformationEpsilonModel = NewRangedConcreteProperty(0.5, 0.01, 5.0, 0.05);
  m_DeformationStationaryVelocityModel = NewSimpleConcreteProperty(true);
  m_ShowDeformationGridModel = NewSimpleConcreteProperty(true);
  m_LiveWarpDisplayModel = NewSimpleConcreteProperty(true);

  // Mask model
  m_UseSegmentationAsMaskModel = NewSimpleConcreteProperty(false);

  m_LastMetricValueModel = NewSimpleConcreteProperty(0.0);

  // Multi-resolution
  m_CoarsestResolutionLevelModel = wrapGetterSetterPairAsProperty(
        this,
        &Self::GetCoarsestResolutionLevelValueAndRange,
        &Self::SetCoarsestResolutionLevelValue);

  m_FinestResolutionLevelModel = wrapGetterSetterPairAsProperty(
        this,
        &Self::GetFinestResolutionLevelValueAndRange,
        &Self::SetFinestResolutionLevelValue);

  // Initialize the moving layer ID to be -1
  m_MovingLayerId = NOID;

  // Free rotation mode is off
  m_FreeRotationModeModel = NewSimpleConcreteProperty(false);
  Rebroadcast(m_FreeRotationModeModel, ValueChangedEvent(), ModelUpdateEvent());
  Rebroadcast(m_FreeRotationModeModel, ValueChangedEvent(), StateMachineChangeEvent());

  // Set up the metric renderer
  m_RegistrationProgressRenderer = OptimizationProgressRenderer::New();
  m_RegistrationProgressRenderer->SetModel(this);

  m_Driver = NULL;
  m_Parent = NULL;
  m_GreedyAPI = NULL;

  // Deformable pTVreg state
  m_DeformableProcess          = NULL;
  m_DeformableLogWidget        = nullptr;
  m_DeformableStatusLabel      = nullptr;
  m_DeformableProgressBar      = nullptr;
  m_DeformableFixedLayerId     = 0;
  m_DeformableMovingLayerId    = 0;
  m_DeformablePreviewLayerId   = 0;
  m_DeformableNumLevels        = 0;
  m_DeformableSawDone          = false;
}

RegistrationModel::~RegistrationModel()
{

}


void RegistrationModel::ResetOnMainImageChange()
{
  if(m_Driver->GetIRISImageData()->IsMainLoaded())
    {
    ImageWrapperBase* main_img = m_Driver->GetIRISImageData()->GetMain();
    Vector3ui main_dim = main_img->GetSize();

    // Reset the center of rotation to the center voxel of the main image
    itk::Index<3> center;
    for(int i = 0; i < 3; i++)
      center[i] = main_dim[i] / 2;
    main_img->GetImageBase()->TransformIndexToPhysicalPoint(center, m_RotationCenter);
    this->UpdateManualParametersFromWrapper(false, true);

    // Reset the multi-resolution pyramid based on some heuristics
    int dim_min = main_dim.min_value();
    int dim_max = main_dim.max_value();

    // The coarsest factor may not exceed smallest image dimension
    int coarse_ub_1 = (int) (log2(dim_min));

    // It does not make sense to do multi-resolution after the largest
    // dimension has been reduced below 32. For example, for an image
    // 300x140x120, 8x gives 37x17x15 but 16x would be pointless. But
    // for an image that's 512x512x200 we want to offer 16x
    int coarse_ub_2 = (int) (log2(dim_max / 32));

    // We typically want to do registration at the at most two coarsest levels
    m_CoarsestResolutionLevel = std::max(0, std::min(coarse_ub_1, coarse_ub_2));
    m_FinestResolutionLevel = std::max(0, m_CoarsestResolutionLevel - 1);

    // Update the domain with "1x", "2x", and so on
    m_ResolutionLevelDomain.clear();
    for(int i = 0; i <= m_CoarsestResolutionLevel; i++)
      {
      std::ostringstream oss;
      oss << (1 << i) << "x";
      m_ResolutionLevelDomain[i] = oss.str();
      }
    }
}

/*
class RegistrationModelCostFunction : public vnl_least_squares_function
{
public:
  typedef RegistrationModel::Vec3 Vec3;
  typedef RegistrationModel::Mat3 Mat3;
  typedef RegistrationModel::Mat4 Mat4;

  RegistrationModelCostFunction(const RegistrationModel *model, const Mat4 &target)
    : vnl_least_squares_function(12, 12, vnl_least_squares_function::no_gradient)
  {
    m_Model = model;
    m_Target = target;
    m_Iter = 0;
  }

  virtual void f(vnl_vector<double> const& x, vnl_vector<double>& fx) ITK_OVERRIDE
  {
    vnl_vector_fixed<double, 3> euler_angles = x.extract(3, 0);
    vnl_vector_fixed<double, 3> translation = x.extract(3, 3);
    vnl_vector_fixed<double, 3> scales = x.extract(3, 6);
    vnl_vector_fixed<double, 3> shear_euler_angles = x.extract(3, 9);

    // Get the matrix
    Mat4 M = m_Model->MapParametersToAffineTransform(
               euler_angles, translation, scales, shear_euler_angles);

    // Get the target affine matrix
    double del = (M - m_Target).frobenius_norm();

    // Fill out the residuals
    for(unsigned int i = 0; i < 3; i++)
      for(unsigned int j = 0; j < 4; j++)
        fx[i * 4 + j] = m_Target(i,j) - M(i,j);

    // Report
    printf("Powell: Iter %5d   Cost %8.6f   Param: ", m_Iter++, del);
    std::cout << x << std::endl;
  }

protected:
  const RegistrationModel *m_Model;
  unsigned int m_Iter;
  Mat4 m_Target;
};
*/

#include <vnl/algo/vnl_symmetric_eigensystem.h>

void RegistrationModel::UpdateManualParametersFromWrapper(bool reset_flips, bool force_update)
{
  // If there is no layer, we just invalidate the parameters
  ImageWrapperBase *layer = this->GetMovingLayerWrapper();
  if(!layer)
    {
    // Invalidate the parameters
    m_ManualParam.LayerID = NOID;
    return;
    }

  // Check if the data we have is already current
  if(!force_update &&
     m_MovingLayerId == m_ManualParam.LayerID &&
     layer->GetITKTransform()->GetTimeStamp() <= m_ManualParam.UpdateTime)
    return;

  // Get the current transform
  this->GetMovingTransform(m_ManualParam.AffineMatrix, m_ManualParam.AffineOffset);

  // Perform the SVD of the affine matrix, which allows us to do polar decomposition
  Mat3 A = m_ManualParam.AffineMatrix.GetVnlMatrix();
  Vec3 b = m_ManualParam.AffineOffset.GetVnlVector();
  vnl_svd<double> svd(A.as_ref());

  // Get the orthonormal part of A and the positive semi-definite part of A
  Mat3 R = svd.U() * svd.V().transpose();
  Mat3 P = svd.U() * svd.W() * svd.U().transpose();
  Mat3 Pinv = svd.U() * svd.Winverse() * svd.U().transpose();

  // If R matrix has negative determinant, multiplyyboth matrices by -1, making it
  // a proper rotation matrix
  double det_R = vnl_det(R);
  if(det_R < 0.0)
    {
    R *= -1.0;
    P *= -1.0;
    Pinv *= -1.0;
    }

  // Get the direction matrix (from voxel coordinates to physical coordinates)
  Mat3 Q = this->GetMovingLayerWrapper()->GetImageBase()->GetDirection().GetVnlMatrix();

  // Get the inverse direction matrix
  Mat3 Qinv = this->GetMovingLayerWrapper()->GetImageBase()->GetDirection().GetInverse();

  // The matrix P must be mapped into the voxel space of the moving image, this is where the
  // scaling and flipping actually makes sense
  Mat3 Pvox = Qinv * P * Q;

  // Now the Pvox matrix must be decomposed into scaling and shearing parts. This can be done
  // using eigendecomposition, but we must be careful to assign scaling and shearing to the
  // correct axes.
  vnl_symmetric_eigensystem<double> eigen(Pvox.as_ref());
  Mat3 S; S.fill(0.0); S.set_diagonal(eigen.D.get_diagonal());
  Mat3 B = eigen.V;

  // The eigenvalues and vectors are sorted from largest to smallest, but we want them to be
  // in the order of x, y and z. Eigenvectors are the columns of B. Find the reorder matrix
  // which has the highest trace when multiplied with B, and this should be the reorder
  // matrix to use.
  Mat3 reorder[6], best_reorder;
  double max_reorder_fit;
  for(unsigned int a = 0, i = 0; a < 3; a++)
    {
    for(unsigned int b = 1; b <= 2; b++, i++)
      {
      // Create the reorder matrix
      reorder[i].fill(0.0);
      reorder[i](0,a) = 1.0;
      reorder[i](1,(a+b) % 3) = 1.0;
      reorder[i](2,(a+2*b) % 3) = 1.0;

      // Compute the dot products with the eigenvectors
      double fit = (reorder[i] * B).get_diagonal().one_norm();
      if(i == 0 || fit > max_reorder_fit)
        {
        max_reorder_fit = fit;
        best_reorder = reorder[i];
        }
      }
    }

  // Apply the reorder matrix to everything (check transpose here)
  B = B * best_reorder;
  S = best_reorder.transpose() * S * best_reorder;

  // If B has negative determinant, multiply it by -1. This has no effect on S
  if(vnl_det(B) < 0.0)
    B *= -1.0;

  // Finally, at this point we have matrices of scales, shears and rotation. We have not
  // yet handled the flips, but we can do that later I guess. Now we have to work out all
  // the translations. We know that point x in physical space moves to Ax + b. But now we
  // have to set all the translations. There is some ugly arithmetic to compute the
  // translation vector, taking into account that the rotation is around the center of
  // rotation and the P matrix is around the center of the moving image

  // Get the center of rotation in LPS coords
  itk::Point<double, 3> ptCenter = m_RotationCenter;
  Vec3 crot = ptCenter.GetVnlVector();

  // Get the moving image center in LPS coords
  itk::ContinuousIndex<double,3> cimg_idx;
  itk::Point<double, 3> cimg_pt;
  for(unsigned int i = 0; i < 3; i++)
    cimg_idx[i] =
        layer->GetImageBase()->GetLargestPossibleRegion().GetIndex()[i] +
        0.5 * layer->GetImageBase()->GetLargestPossibleRegion().GetSize()[i];
  layer->GetImageBase()->TransformContinuousIndexToPhysicalPoint(cimg_idx, cimg_pt);

  // This is the center of the moving image in physical space.
  Vec3 cimg = cimg_pt.GetVnlVector();

  // Compute the translation vector
  Vec3 v_tran =  Pinv * (b - cimg) + cimg + R * crot - crot;

  // We now have two rotation matrices that must be mapped to euler angles.
  m_ManualParam.EulerAngles = this->MapRotationMatrixToEulerAngles(R);
  m_ManualParam.Translation = v_tran;
  m_ManualParam.ShearingEulerAngles = this->MapRotationMatrixToEulerAngles(B);

  // Handle the scaling and the flips
  for(unsigned int a = 0; a < 3; a++)
    {
    m_ManualParam.Flip[a] = S(a,a) < 0.0;
    m_ManualParam.Scaling[a] = fabs(S(a,a));
    }

  // Sanity check: compare A/b to what we would get from the parameters
  Mat4 M_test = this->MapParametersToAffineTransform(m_ManualParam.EulerAngles,
                                                     m_ManualParam.Translation,
                                                     m_ManualParam.Scaling,
                                                     m_ManualParam.ShearingEulerAngles);


  Mat4 M_input = this->make_homog(A, b);
  double error_M = (M_test - M_input).frobenius_norm();
  if(error_M > 1.0e-6)
    {
    std::cerr << "Matrix/Parameter mismatch" << std::endl;
    std::cerr << "Input Affine Transform:" << std::endl;
    std::cerr << M_input << std::endl;
    std::cerr << "Reconstructed Affine Transform:" << std::endl;
    std::cerr << M_test << std::endl;
    std::cerr << "P-test:" << (P * Pinv) << std::endl;
    std::cerr << "Done" << std::endl;
    }

  // Compute the range of the translation. This is based on the bounding box
  // that contains both images in their native space
  Vector3d ext_min_ref, ext_max_ref, ext_min_mov, ext_max_mov;
  GetImagePhysicalExtents(layer->GetImageBase(), ext_min_mov, ext_max_mov);
  GetImagePhysicalExtents(layer->GetReferenceSpace(), ext_min_ref, ext_max_ref);
  Vector3d ext_min = vector_min(ext_min_ref, ext_min_mov);
  Vector3d ext_max = vector_max(ext_max_ref, ext_max_mov);
  Vector3d ext_range = ext_max - ext_min;

  // Compute the step size of the translation - it should be smaller than 1/10 of the min-spacing
  double min_spacing = 1e100;
  for(int i = 0; i < 3; i++)
    {
    min_spacing = std::min(layer->GetImageBase()->GetSpacing()[i], min_spacing);
    min_spacing = std::min(layer->GetReferenceSpace()->GetSpacing()[i], min_spacing);
    }

  double tran_step = pow(10, floor(log10(min_spacing / 10)));

  m_ManualParam.TranslationRange.Set(-ext_range, ext_range, Vector3d(tran_step, tran_step, tran_step));
  m_ManualParam.LayerID = m_MovingLayerId;
  m_ManualParam.UpdateTime = layer->GetITKTransform()->GetTimeStamp();

  this->InvokeEvent(ModelUpdateEvent());
}

RegistrationModel::Mat4
RegistrationModel::make_homog(const Mat3 &A, const Vec3 &b)
{
  Mat4 M; M.set_identity();
  for(unsigned int i = 0; i < 3; i++)
    {
    for(unsigned int j = 0; j < 3; j++)
      M(i,j) = A(i,j);
    M(i,3) = b[i];
    }
  return M;
  }

SmartPtr<RegistrationModel::AffineTransform>
RegistrationModel
::MakeTransform(const ITKMatrixType &matrix, const ITKVectorType &offset) const
{
  AffineTransform::Pointer affine = AffineTransform::New();
  affine->SetMatrix(matrix);
  affine->SetOffset(offset);
  return affine;
}

SmartPtr<RegistrationModel::AffineTransform>
RegistrationModel
::MakeIdentityTransform() const
{
  ITKMatrixType matrix;
  ITKVectorType offset;
  matrix.SetIdentity();
  offset.Fill(0.0);
  return MakeTransform(matrix, offset);
}

RegistrationModel::Mat3
RegistrationModel::MapEulerAnglesToRotationMatrix(const Vec3 &euler_angles) const
{
  // Create a 4x4 transform that rotates by Euler angles while preserving the center
  typedef itk::Euler3DTransform<double> EulerTransform;
  EulerTransform::Pointer euler = EulerTransform::New();
  euler->SetRotation(euler_angles[0], euler_angles[1], euler_angles[2]);
  return euler->GetMatrix().GetVnlMatrix();
}

RegistrationModel::Vec3
RegistrationModel::MapRotationMatrixToEulerAngles(const Mat3 &rotation) const
{
  typedef itk::Euler3DTransform<double> EulerTransform;
  EulerTransform::Pointer euler = EulerTransform::New();
  try
    {
    euler->SetMatrix(ITKMatrixType(rotation));
    Vec3 ea(euler->GetAngleX(), euler->GetAngleY(), euler->GetAngleZ());

    // Make sure the inverse is right
    Mat3 Rtest = this->MapEulerAnglesToRotationMatrix(ea);
    if((Rtest-rotation).frobenius_norm() > 1e-6)
      {
      std::cerr << "R mistmatch: " << rotation << Rtest << std::endl;
      std::cerr << "rotation det: " << vnl_det(rotation) << ", " << vnl_det(Rtest) << std::endl;
      }
    return ea;
    }
  catch (itk::ExceptionObject &)
    {
    std::cerr << "Non-orthogonal matrix" << std::endl;
    return Vec3(0.0, 0.0, 0.0);
    }
}

RegistrationModel::Mat4
RegistrationModel::MapParametersToAffineTransform(
    const Vec3 &euler_angles, const Vec3 &translation,
    const Vec3 &scales, const Vec3 &shear_euler_angles) const
{
  ImageWrapperBase *layer = this->GetMovingLayerWrapper();

  // Convert the first set of Euler angles to a matrix
  Mat3 R = MapEulerAnglesToRotationMatrix(euler_angles);

  // Compute the offset to that the rotation preserves the center
  itk::Point<double, 3> ptCenter = m_RotationCenter;
  Vec3 crot = ptCenter.GetVnlVector();

  // Compute the rotation around the center
  Mat4 M_rotation = make_homog(R, crot - R * crot);

  // Create a 4x4 transform that handles translation
  Mat3 eye3; eye3.set_identity();
  Mat4 M_translation = make_homog(eye3, translation);

  // Create the rigid transform in physical space.
  Mat4 M_rigid = M_translation * M_rotation;

  // The scaling, shearing and flipping parameters are specified relative to the moving image
  // voxel coordinate frame (that's what makes sense, otherwise as you rotate the image, the
  // scaling will turn into shearing. Also these transformations keep the center of the moving
  // image intact, in other words, the scaling and shearing is relative to the moving image center
  Mat3 S; S.set_identity();
  for(unsigned int i = 0; i < 3; i++)
    S(i,i) = scales[i] * (m_ManualParam.Flip[i] ? -1.0 : 1.0);

  // Create a shearing matrix
  Mat3 B = this->MapEulerAnglesToRotationMatrix(shear_euler_angles);

  // The shearing matrix
  Mat3 BtSB = B * S * B.transpose();

  // Get the direction matrix (from voxel coordinates to physical coordinates)
  Mat3 Q = this->GetMovingLayerWrapper()->GetImageBase()->GetDirection().GetVnlMatrix();

  // Get the inverse direction matrix
  Mat3 Qinv = this->GetMovingLayerWrapper()->GetImageBase()->GetDirection().GetInverse();

  // Get the moving image center in LPS coords
  itk::ContinuousIndex<double,3> cimg_idx;
  itk::Point<double, 3> cimg_pt;
  for(unsigned int i = 0; i < 3; i++)
    cimg_idx[i] =
        layer->GetImageBase()->GetLargestPossibleRegion().GetIndex()[i] +
        0.5 * layer->GetImageBase()->GetLargestPossibleRegion().GetSize()[i];
  layer->GetImageBase()->TransformContinuousIndexToPhysicalPoint(cimg_idx, cimg_pt);

  // This is the center of the moving image in physical space.
  Vec3 cimg = cimg_pt.GetVnlVector();

  // Get the matrix in physical space that corresponds to shearing/scaling in voxel space
  Mat3 S_scale_shear = Q * BtSB * Qinv;

  // Shearing scaling transformation should keep the center of the moving image in the same place
  Mat4 M_scale_shear = make_homog(S_scale_shear, cimg - S_scale_shear * cimg);

  // This is the trasnform in RAS space
  Mat4 M = M_scale_shear * M_rigid;

  // Return this matrix
  return M;
}


void RegistrationModel::UpdateWrapperFromManualParameters()
{  
  ImageWrapperBase *layer = this->GetMovingLayerWrapper();
  assert(layer);

  // Get the rotation center in world coordinates
  Mat4 M = MapParametersToAffineTransform(
             m_ManualParam.EulerAngles,
             m_ManualParam.Translation,
             m_ManualParam.Scaling,
             m_ManualParam.ShearingEulerAngles);

  // Store the affine transform
  m_ManualParam.AffineMatrix.GetVnlMatrix() = M.extract(3,3);
  m_ManualParam.AffineOffset.SetVnlVector(M.get_column(3).extract(3));

  // Update the layer's transform
  SetMovingTransform(m_ManualParam.AffineMatrix, m_ManualParam.AffineOffset, true);

  // Update the state of the cache
  m_ManualParam.LayerID = m_MovingLayerId;
  m_ManualParam.UpdateTime = layer->GetITKTransform()->GetTimeStamp();
}

void RegistrationModel::ApplyRotation(const Vector3d &axis, double theta)
{
  ImageWrapperBase *layer = this->GetMovingLayerWrapper();
  assert(layer);

  // Create a quaternion transform that will be applied on top of the existing
  // transform
  typedef itk::QuaternionRigidTransform<double> QuaterionTransform;
  QuaterionTransform::Pointer rotation = QuaterionTransform::New();
  QuaterionTransform::VnlQuaternionType quat(axis, theta);

  // Get the rotation center in world coordinates
  itk::Point<double, 3> ptCenter = m_RotationCenter;

  rotation->SetRotation(quat);

  // Figure out the center of rotation. The center of rotation should be preserved by
  // the rotation, i.e. A * ptCenter + b = R(A * ptCenter + b) + \beta
  vnl_matrix_fixed<double, 3, 3> A = m_ManualParam.AffineMatrix.GetVnlMatrix();
  vnl_matrix_fixed<double, 3, 3> R = rotation->GetMatrix().GetVnlMatrix();
  vnl_vector_fixed<double, 3> b = m_ManualParam.AffineOffset.GetVnlVector();
  vnl_vector_fixed<double, 3> C = ptCenter.GetVnlVector();

  auto b_prime = A * C + b - A * (R * C);

  m_ManualParam.AffineMatrix = A * R;
  m_ManualParam.AffineOffset.SetVnlVector(b_prime.as_vector());

  // Update the transform
  this->SetMovingTransform(
        m_ManualParam.AffineMatrix,
        m_ManualParam.AffineOffset);
}

void RegistrationModel::ApplyTranslation(const Vector3d &tran)
{
  // Get the current transform
  ITKMatrixType matrix; ITKVectorType offset;
  this->GetMovingTransform(matrix, offset);

  // Add the translation to the offset
  offset.SetVnlVector(offset.GetVnlVector() - matrix.GetVnlMatrix() * tran);

  // Update the offset
  this->SetMovingTransform(matrix, offset);
}



void RegistrationModel::SetRotationCenter(const Vector3i &pos)
{
  // pos is in reference space voxels; store it as a physical point
  auto *ref = m_Driver->GetCurrentImageData()->GetReferenceSpace();
  if(!ref)
    return;
  ref->TransformIndexToPhysicalPoint(to_itkIndex(pos), m_RotationCenter);
  this->UpdateManualParametersFromWrapper(false, true);
}

Vector3i RegistrationModel::GetRotationCenter() const
{
  // The nearest reference space voxel to the stored physical point
  auto *ref = m_Driver->GetCurrentImageData()->GetReferenceSpace();
  if(!ref)
    return Vector3i(0, 0, 0);
  itk::Index<3> idx = ref->TransformPhysicalPointToIndex(m_RotationCenter);
  return Vector3i(idx);
}

void RegistrationModel::SetMovingTransform(const RegistrationModel::ITKMatrixType &matrix,
                                           const RegistrationModel::ITKVectorType &offset,
                                           bool skipParameterUpdate)
{
  // Create a new transform
  AffineTransform::Pointer affine = MakeTransform(matrix, offset);

  // Create a new euler transform
  ImageWrapperBase *layer = this->GetMovingLayerWrapper();
  layer->SetITKTransform(layer->GetReferenceSpace(), affine);

  // If the moving layer is the main layer, also apply this transform to the segmentation
  auto *cid = m_Driver->GetCurrentImageData();
  if(layer == cid->GetMain())
    {
    for(auto it = cid->GetLayers(LABEL_ROLE); !it.IsAtEnd(); ++it)
      it.GetLayer()->SetITKTransform(cid->GetMain()->GetReferenceSpace(), affine);
    }

  // Update our parameters
  if (!skipParameterUpdate)
    this->UpdateManualParametersFromWrapper(false, false);
}

void RegistrationModel::GetMovingTransform(ITKMatrixType &matrix, ITKVectorType &offset)
{
  // Get the transform
  ImageWrapperBase *layer = this->GetMovingLayerWrapper();
  const ImageWrapperBase::ITKTransformType *transform = layer->GetITKTransform();

  // TODO: in the future it might make more sense to stick to a single kind of
  // transform in the ImageWrapper instead of allowing different transform
  // classes. Using multiple classes seems pointless.
  typedef itk::MatrixOffsetTransformBase<double, 3, 3> TransformBase;
  const TransformBase *tb = dynamic_cast<const TransformBase *>(transform);
  matrix.SetIdentity();
  offset.Fill(0.0);
  if(tb)
    {
    matrix = tb->GetMatrix();
    offset = tb->GetOffset();
    }
}

ImageWrapperBase *RegistrationModel::GetMovingLayerWrapper() const
{
  if(m_MovingLayerId == NOID)
    return NULL;

  return m_Driver->GetCurrentImageData()->FindLayer(m_MovingLayerId, false, MAIN_ROLE | OVERLAY_ROLE);
}

void RegistrationModel::SetIterationCommand(itk::Command *command)
{
  m_IterationCommand = command;
}

#include "GreedyAPI.h"

void RegistrationModel::RunAutoRegistration()
{
  if(this->GetTransformation() == DEFORMABLE)
    {
    // Deformable registration needs a good initialization. Run a full affine
    // registration first, then refine it with the deformable warp model.
    this->RunAffineRegistration(true);

    // Now run the deformable step, using the affine result as the initial
    // transform applied to the moving image
    this->RunDeformableRegistration();
    }
  else
    {
    this->RunAffineRegistration();
    }
}

void RegistrationModel::RunAffineRegistration(bool force_affine)
{
  // Obtain the fixed and moving images.
  ImageWrapperBase *fixed = this->GetParent()->GetDriver()->GetCurrentImageData()->GetMain();
  ImageWrapperBase *moving = this->GetMovingLayerWrapper();

  // TODO: for now, we are not supporting vector image registration, only registration between
  // scalar components; and we use the default scalar component.
  ImageWrapperBase::FloatVectorImageType *fixed_cast =
      fixed->GetDefaultScalarRepresentation()->CreateCastToFloatVectorPipeline("RegistrationModel");

  ImageWrapperBase::FloatVectorImageType *moving_cast =
      moving->GetDefaultScalarRepresentation()->CreateCastToFloatVectorPipeline("RegistrationModel");


  // Update the cast filters so the buffers are loaded
  //   Greedy is using BufferredRegion to create cost functions.
  //   Without updating, the bufferred region will be [0,0,0],
  //   and it will cause divide-by-zero error on the greedy side
  if(fixed_cast->GetSource()) fixed_cast->GetSource()->Update();
  if(moving_cast->GetSource()) moving_cast->GetSource()->Update();

  // Caster for the mask image - declared here so that SmartPtr does not go out of scope
  ImageWrapperBase::FloatImageType *mask_cast = nullptr;

  // Set up the parameters for greedy registration
  GreedyParameters param;

  // Create an API object
  m_GreedyAPI = new GreedyAPI();

  // Create an imput group and configure the fixed and moving images
  GreedyInputGroup ig;
  ImagePairSpec ip;
  ip.weight = 1.0;
  ip.fixed = "FIXED_IMAGE";
  ip.moving = "MOVING_IMAGE";
  ig.inputs.push_back(ip);

  // Pass the actual images to the cache
  m_GreedyAPI->AddCachedInputObject(ip.fixed, fixed_cast);
  m_GreedyAPI->AddCachedInputObject(ip.moving, moving_cast);

  // Mask image
  if(this->GetUseSegmentationAsMask())
    {
    ig.fixed_mask = "GRADIENT_MASK";
    ImageWrapperBase *seg = this->GetParent()->GetDriver()->GetSelectedSegmentationLayer();
    mask_cast = seg->GetDefaultScalarRepresentation()->CreateCastToFloatPipeline("RegistrationModel");
    if(mask_cast->GetSource())
      mask_cast->GetSource()->UpdateLargestPossibleRegion();
    m_GreedyAPI->AddCachedInputObject(ig.fixed_mask, mask_cast);
    }

  // Set up the metric
  switch(m_SimilarityMetricModel->GetValue())
    {
    case NCC:
      param.metric = GreedyParameters::NCC;
      param.metric_radius = std::vector<int>(3, 4);
      break;
    case NMI:
      param.metric = GreedyParameters::NMI;
      break;
    default:
      param.metric = GreedyParameters::SSD;
      break;
    };

  // Set up the degrees of freedom
  if(!force_affine && m_TransformationModel->GetValue() == RIGID)
    param.affine_dof = GreedyParameters::DOF_RIGID;
  else
    param.affine_dof = GreedyParameters::DOF_AFFINE;

  // Set up the pyramid
  param.iter_per_level.clear();
  for(int k = m_CoarsestResolutionLevel; k >= 0; k--)
    {
    if(k >= m_FinestResolutionLevel)
      param.iter_per_level.push_back(100);
    else
      param.iter_per_level.push_back(0);
    }

  // Create a transform spec
  param.affine_init_mode = RAS_FILENAME;
  param.affine_init_transform.filename = "INPUT_TRANSFORM";
  param.affine_init_transform.exponent = 1;

  // Add the input group to the parameters
  //  GreedyParameters may create an empty input group during contruction
  //  Remove the defaultly constructed group, replace it with ig
  if (param.input_groups.size() > 0)
    param.input_groups.clear();

  param.input_groups.push_back(ig);

  // Pass the input transformation object to the cache
  ITKMatrixType matrix; ITKVectorType offset;
  this->GetMovingTransform(matrix, offset);

  // Unfortunately, we have to cast to float, argh!
  typedef itk::MatrixOffsetTransformBase<double, 3, 3> TransformType;
  TransformType::Pointer tran = TransformType::New();
  tran->SetMatrix(matrix);
  tran->SetOffset(offset);

  // Finally pass the float transform to the API
  m_GreedyAPI->AddCachedInputObject(param.affine_init_transform.filename, tran);

  // Pass the output string - same as the input transform
  param.output = param.affine_init_transform.filename;

  // Handle intermediate data
  if(m_IterationCommand)
    {
    typedef itk::MemberCommand<Self> CommandType;
    CommandType::Pointer cmd = CommandType::New();
    cmd->SetCallbackFunction(this, &RegistrationModel::IterationCallback);
    param.output_intermediate = param.affine_init_transform.filename;
    tran->AddObserver(itk::ModifiedEvent(), cmd);
    }

  // Run the registration
  m_GreedyAPI->RunAffine(param);

  // Now, the transform tran should hold our matrix and offset
  this->SetMovingTransform(tran->GetMatrix(), tran->GetOffset());

  // Delete the API
  delete(m_GreedyAPI); m_GreedyAPI = NULL;

  // Release the pipelines
  fixed->GetDefaultScalarRepresentation()->ReleaseInternalPipeline("RegistrationModel");
  moving->GetDefaultScalarRepresentation()->ReleaseInternalPipeline("RegistrationModel");
  if(mask_cast)
    this->GetParent()->GetDriver()->GetSelectedSegmentationLayer()->ReleaseInternalPipeline("RegistrationModel");
}

void RegistrationModel::RunDeformableRegistration()
{
  // Clear any state left over from a previous deformable run
  this->ClearDeformation();

  // Obtain the fixed and moving images.
  ImageWrapperBase *fixed = this->GetParent()->GetDriver()->GetCurrentImageData()->GetMain();
  ImageWrapperBase *moving = this->GetMovingLayerWrapper();

  ImageWrapperBase::FloatVectorImageType *fixed_cast =
      fixed->GetDefaultScalarRepresentation()->CreateCastToFloatVectorPipeline("RegistrationModel");

  ImageWrapperBase::FloatVectorImageType *moving_cast =
      moving->GetDefaultScalarRepresentation()->CreateCastToFloatVectorPipeline("RegistrationModel");

  // Update the cast filters so the buffers are loaded (see RunAffineRegistration)
  if(fixed_cast->GetSource()) fixed_cast->GetSource()->Update();
  if(moving_cast->GetSource()) moving_cast->GetSource()->Update();

  // Caster for the mask image
  ImageWrapperBase::FloatImageType *mask_cast = nullptr;

  // Create an API object and configure the inputs
  m_GreedyAPI = new GreedyAPI();

  GreedyInputGroup ig;
  ImagePairSpec ip;
  ip.weight = 1.0;
  ip.fixed = "FIXED_IMAGE";
  ip.moving = "MOVING_IMAGE";
  ig.inputs.push_back(ip);

  // Pass the actual images to the cache
  m_GreedyAPI->AddCachedInputObject(ip.fixed, fixed_cast);
  m_GreedyAPI->AddCachedInputObject(ip.moving, moving_cast);

  // Mask image
  if(this->GetUseSegmentationAsMask())
    {
    ig.fixed_mask = "GRADIENT_MASK";
    ImageWrapperBase *seg = this->GetParent()->GetDriver()->GetSelectedSegmentationLayer();
    mask_cast = seg->GetDefaultScalarRepresentation()->CreateCastToFloatPipeline("RegistrationModel");
    if(mask_cast->GetSource())
      mask_cast->GetSource()->UpdateLargestPossibleRegion();
    m_GreedyAPI->AddCachedInputObject(ig.fixed_mask, mask_cast);
    }

  GreedyParameters param;

  // Set up the metric
  switch(m_SimilarityMetricModel->GetValue())
    {
    case NCC:
      param.metric = GreedyParameters::NCC;
      param.metric_radius = std::vector<int>(3, 4);
      break;
    case NMI:
      param.metric = GreedyParameters::NMI;
      break;
    default:
      param.metric = GreedyParameters::SSD;
      break;
    };

  // Set up the multi-resolution schedule (iterations per level)
  param.iter_per_level.clear();
  for(int k = m_CoarsestResolutionLevel; k >= 0; k--)
    {
    if(k >= m_FinestResolutionLevel)
      param.iter_per_level.push_back(this->GetDeformationIterations());
    else
      param.iter_per_level.push_back(0);
    }

  // Deformable parameters
  const int nlevels = param.iter_per_level.size();
  param.epsilon_per_level = std::vector<double>(nlevels, this->GetDeformationEpsilon());
  const bool physical_units = (this->GetDeformationSigmaUnits() == PHYSICAL_UNITS);
  param.sigma_pre = SmoothingParameters(this->GetDeformationSigmaPre(), physical_units);
  param.sigma_post = SmoothingParameters(this->GetDeformationSigmaPost(), physical_units);
  param.warp_exponent = 6;
  param.warp_precision = 0.1;
  param.flag_stationary_velocity_mode = this->GetDeformationStationaryVelocity();
  param.threads = 0;

  // The affine result computed by the initialization step is passed as the
  // moving pre-transform, so greedy computes the residual deformation in the
  // fixed image space (analogous to the greedy CLI -it option).
  ITKMatrixType matrix; ITKVectorType offset;
  this->GetMovingTransform(matrix, offset);
  typedef itk::MatrixOffsetTransformBase<double, 3, 3> TransformType;
  TransformType::Pointer affine = TransformType::New();
  affine->SetMatrix(matrix);
  affine->SetOffset(offset);
  m_GreedyAPI->AddCachedInputObject("INPUT_TRANSFORM", affine.GetPointer());
  ig.moving_pre_transforms.push_back(TransformSpec("INPUT_TRANSFORM", 1.0));

  // Clear the default input group and push ours
  if(param.input_groups.size() > 0)
    param.input_groups.clear();
  param.input_groups.push_back(ig);

  // Output the warp through the cache (never written to disk)
  GreedyAPI::VectorImagePointer warp_out = GreedyAPI::VectorImageType::New();
  m_GreedyAPI->AddCachedOutputObject("DEFORMABLE_OUTPUT", warp_out.GetPointer(), false);
  param.output = "DEFORMABLE_OUTPUT";

  // Run the deformable registration
  m_GreedyAPI->RunDeformable(param);

  // Extract the displacement field into a member image so it stays valid after
  // the API object is destroyed
  m_DeformationFieldImage = DeformationFieldImageType::New();
  m_DeformationFieldImage->CopyInformation(warp_out);
  m_DeformationFieldImage->SetRegions(warp_out->GetBufferedRegion());
  m_DeformationFieldImage->SetNumberOfComponentsPerPixel(warp_out->GetNumberOfComponentsPerPixel());
  m_DeformationFieldImage->Allocate();

  typedef itk::ImageRegionConstIterator<GreedyAPI::VectorImageType> WarpSourceIter;
  typedef itk::ImageRegionIterator<DeformationFieldImageType> WarpDestIter;
  WarpSourceIter sit(warp_out, warp_out->GetBufferedRegion());
  WarpDestIter dit(m_DeformationFieldImage, m_DeformationFieldImage->GetBufferedRegion());
  for(sit.GoToBegin(), dit.GoToBegin(); !sit.IsAtEnd(); ++sit, ++dit)
    {
    DeformationFieldImageType::PixelType v(3);
    for(unsigned int c = 0; c < 3; c++)
      v[c] = static_cast<float>(sit.Get()[c]);
    dit.Set(v);
    }

  // Apply the deformation to the moving layer (live display + optional grid)
  this->ApplyDeformationToMovingLayer();

  // Delete the API
  delete(m_GreedyAPI); m_GreedyAPI = NULL;

  // Release the pipelines
  fixed->GetDefaultScalarRepresentation()->ReleaseInternalPipeline("RegistrationModel");
  moving->GetDefaultScalarRepresentation()->ReleaseInternalPipeline("RegistrationModel");
  if(mask_cast)
    this->GetParent()->GetDriver()->GetSelectedSegmentationLayer()->ReleaseInternalPipeline("RegistrationModel");
}

void RegistrationModel::ApplyDeformationToMovingLayer()
{
  if(!m_DeformationFieldImage || m_DeformationFieldImage->GetBufferedRegion().GetNumberOfPixels() == 0)
    return;

  ImageWrapperBase *moving = this->GetMovingLayerWrapper();
  if(!moving)
    return;

  // Build a displacement field transform from the (float) warp field. greedy
  // computes warp in the fixed image space with physical (mm) displacements,
  // so a DisplacementFieldTransform samples it directly.
  typedef DeformationFieldTransformType::DisplacementFieldType DisplacementFieldType;
  DisplacementFieldType::Pointer dfield = DisplacementFieldType::New();
  dfield->CopyInformation(m_DeformationFieldImage);
  dfield->SetRegions(m_DeformationFieldImage->GetBufferedRegion());
  dfield->Allocate();

  // Convert the float vector image to a double vector field
  typedef itk::ImageRegionConstIterator<DeformationFieldImageType> SrcIterator;
  typedef itk::ImageRegionIterator<DisplacementFieldType> DstIterator;
  SrcIterator sit(m_DeformationFieldImage, m_DeformationFieldImage->GetBufferedRegion());
  DstIterator dit(dfield, dfield->GetBufferedRegion());
  for(sit.GoToBegin(), dit.GoToBegin(); !sit.IsAtEnd(); ++sit, ++dit)
    {
    typename DisplacementFieldType::PixelType v;
    for(unsigned int c = 0; c < 3; c++)
      v[c] = sit.Get()[c];
    dit.Set(v);
    }

  m_DeformationFieldTransform = DeformationFieldTransformType::New();
  m_DeformationFieldTransform->SetDisplacementField(dfield);

  // Live warped display: compose the displacement field with the affine
  // transform on the moving layer's slicers
  if(this->GetLiveWarpDisplay())
    moving->SetDeformationField(m_DeformationFieldTransform);

  // Also expose the warp as a vector overlay, so it can be visualized with the
  // deformation grid display mode (and saved / hidden at will)
  if(this->GetShowDeformationGrid() || !this->GetLiveWarpDisplay())
    this->CreateWarpOverlay(m_DeformationFieldImage);
}

void RegistrationModel::CreateWarpOverlay(const DeformationFieldImageType *field)
{
  // The warp overlay is a single-volume 4D vector image sharing the reference
  // space of the main (fixed) image
  typedef itk::VectorImage<float, 4> Field4DType;
  Field4DType::Pointer field4d = Field4DType::New();

  auto reg3 = field->GetBufferedRegion();
  typename Field4DType::RegionType reg4;
  for(int d = 0; d < 3; d++)
    {
    reg4.SetIndex(d, reg3.GetIndex(d));
    reg4.SetSize(d, reg3.GetSize(d));
    }
  reg4.SetIndex(3, 0);
  reg4.SetSize(3, 1);

  field4d->SetRegions(reg4);
  field4d->SetNumberOfComponentsPerPixel(field->GetNumberOfComponentsPerPixel());
  field4d->Allocate();
  memcpy(field4d->GetPixelContainer()->GetBufferPointer(),
         field->GetPixelContainer()->GetBufferPointer(),
         reg3.GetNumberOfPixels() * field->GetNumberOfComponentsPerPixel() * sizeof(float));

  // The 4D image must have a size-1 time axis; CopyInformation does not handle
  // the 4th dimension, so set spacing/origin explicitly from the 3D field
  {
  auto spc = field->GetSpacing();
  auto org = field->GetOrigin();
  auto dir = field->GetDirection();
  typename Field4DType::SpacingType spc4;
  typename Field4DType::PointType org4;
  typename Field4DType::DirectionType dir4;
  for(int i = 0; i < 4; i++)
    {
    for(int j = 0; j < 4; j++)
      dir4(i,j) = i < 3 && j < 3 ? dir(i,j) : (i == j ? 1.0 : 0.0);
    spc4[i] = i < 3 ? spc[i] : 1.0;
    org4[i] = i < 3 ? org[i] : 0.0;
    }
  field4d->SetSpacing(spc4);
  field4d->SetOrigin(org4);
  field4d->SetDirection(dir4);
  }

  // Build the vector wrapper and add it as an overlay registered to the main
  // (fixed) image space
  auto *gid = m_Driver->GetCurrentImageData();
  WarpOverlayWrapperType::Pointer warpWrap = WarpOverlayWrapperType::New();
  warpWrap->SetImage4D(field4d);
  warpWrap->SetReferenceSpace(gid->GetMain()->GetImageBase());
  warpWrap->SetCustomNickname("greedy warp");

  gid->AddOverlay(warpWrap.GetPointer());
  m_WarpOverlay = warpWrap.GetPointer();

  // Enable deformation grid display so the warp is immediately visible
  AbstractMultiChannelDisplayMappingPolicy *dp =
      dynamic_cast<AbstractMultiChannelDisplayMappingPolicy *>(warpWrap->GetDisplayMapping());
  if(dp)
    {
    MultiChannelDisplayMode mode = dp->GetDisplayMode();
    mode.SelectedScalarRep = SCALAR_REP_COMPONENT;
    mode.SelectedComponent = 0;
    mode.UseRGB = false;
    mode.RenderAsGrid = true;
    dp->SetDisplayMode(mode);
    }
}

bool RegistrationModel::HasDeformationField() const
{
  return m_DeformationFieldTransform.IsNotNull();
}

void RegistrationModel::ClearDeformation()
{
  ImageWrapperBase *moving = this->GetMovingLayerWrapper();
  if(moving)
    moving->ClearDeformation();

  // Remove the warp overlay layer, if one exists
  if(m_WarpOverlay.IsNotNull())
    {
    auto *gid = m_Driver->GetCurrentImageData();
    if(gid->FindLayer(m_WarpOverlay->GetUniqueId(), false, OVERLAY_ROLE))
      gid->UnloadOverlay(m_WarpOverlay);
    m_WarpOverlay = nullptr;
    }

  m_DeformationFieldImage = nullptr;
  m_DeformationFieldTransform = nullptr;
}

void RegistrationModel::SaveWarp(const char *filename)
{
  if(!m_DeformationFieldImage)
    {
    throw IRISException("No deformation field has been computed. Run "
                          "deformable registration first.");
    }

  // The warp field is a 3-component image in the fixed image space
  typedef itk::ImageFileWriter<DeformationFieldImageType> WriterType;
  WriterType::Pointer writer = WriterType::New();
  writer->SetFileName(filename);
  writer->SetInput(m_DeformationFieldImage);
  writer->SetUseCompression(true);
  writer->Update();
}

void RegistrationModel::MatchByMoments(int order)
{
  // Obtain the fixed and moving images.
  ImageWrapperBase *fixed = this->GetParent()->GetDriver()->GetCurrentImageData()->GetMain();
  ImageWrapperBase *moving = this->GetMovingLayerWrapper();

  // TODO: for now, we are not supporting vector image registration, only registration between
  // scalar components; and we use the default scalar component.
  ImageWrapperBase::FloatVectorImageType *fixed_cast =
      fixed->GetDefaultScalarRepresentation()->CreateCastToFloatVectorPipeline("RegistrationModel");

  ImageWrapperBase::FloatVectorImageType *moving_cast =
      moving->GetDefaultScalarRepresentation()->CreateCastToFloatVectorPipeline("RegistrationModel");

  // Update the cast filters so the buffers are loaded
  //   Greedy is using BufferredRegion to create cost functions.
  //   Without updating, the bufferred region will be [0,0,0],
  //   and it will cause divide-by-zero error on the greedy side
  if(fixed_cast->GetSource()) fixed_cast->GetSource()->Update();
  if(moving_cast->GetSource()) moving_cast->GetSource()->Update();

  // Set up the parameters for greedy registration
  GreedyParameters param;

  // Create an API object
  m_GreedyAPI = new GreedyAPI();

  // Configure the fixed and moving images
  GreedyInputGroup ig;
  ImagePairSpec ip;
  ip.weight = 1.0;
  ip.fixed = "FIXED_IMAGE";
  ip.moving = "MOVING_IMAGE";
  ig.inputs.push_back(ip);

  // Pass the actual images to the cache
  m_GreedyAPI->AddCachedInputObject(ip.fixed, fixed_cast);
  m_GreedyAPI->AddCachedInputObject(ip.moving, moving_cast);

  // Set up the metric
  switch(m_SimilarityMetricModel->GetValue())
    {
    case NCC:
      param.metric = GreedyParameters::NCC;
      param.metric_radius = std::vector<int>(3, 4);
      break;
    case NMI:
      param.metric = GreedyParameters::NMI;
      break;
    default:
      param.metric = GreedyParameters::SSD;
      break;
    };

  // Create a transform spec
  param.affine_init_mode = RAS_FILENAME;
  param.affine_init_transform.filename = "INPUT_TRANSFORM";
  param.affine_init_transform.exponent = 1;

  // Add the input group to the parameters
  if (param.input_groups.size() > 0)
    param.input_groups.clear();

  param.input_groups.push_back(ig);

  // Pass the input transformation object to the cache
  ITKMatrixType matrix; ITKVectorType offset;
  this->GetMovingTransform(matrix, offset);

  // Unfortunately, we have to cast to float, argh!
  typedef itk::MatrixOffsetTransformBase<double, 3, 3> TransformType;
  TransformType::Pointer tran = TransformType::New();
  tran->SetMatrix(matrix);
  tran->SetOffset(offset);

  // Finally pass the float transform to the API
  m_GreedyAPI->AddCachedInputObject(param.affine_init_transform.filename, tran);

  // Pass the output string - same as the input transform
  param.output = param.affine_init_transform.filename;

  // Set the order of the moments match
  param.moments_order = order;

  // Run the registration
  m_GreedyAPI->RunAlignMoments(param);

  // Now, the transform tran should hold our matrix and offset
  this->SetMovingTransform(tran->GetMatrix(), tran->GetOffset());

  // Delete the API
  delete(m_GreedyAPI); m_GreedyAPI = NULL;

  // Release the casting pipelines
  fixed->GetDefaultScalarRepresentation()->ReleaseInternalPipeline("RegistrationModel");
  moving->GetDefaultScalarRepresentation()->ReleaseInternalPipeline("RegistrationModel");
}


void RegistrationModel::LoadTransform(const char *filename, TransformFormat format,
                                      bool compose, bool inverse)
{
  using MOTB = AffineTransformHelper::ITKTransformMOTB;
  SmartPtr<MOTB> tran;

  if(format == FORMAT_C3D)
    tran = AffineTransformHelper::ReadAsRASMatrix(filename);
  else
    tran = AffineTransformHelper::ReadAsITKTransform(filename);

  // Update the history
  this->GetParent()->GetSystemInterface()
      ->GetHistoryManager()->UpdateHistory("AffineTransform", filename, true);

  if (inverse)
    tran->GetInverse(tran);

  if (compose)
    {
    auto existing = this->GetMovingLayerWrapper()->GetITKTransform();
    SmartPtr<MOTB> existingMOTB = dynamic_cast<MOTB*>(existing->Clone().GetPointer());

    auto newMatrix = tran->GetMatrix() * existingMOTB->GetMatrix();
    auto newOffset = tran->GetMatrix() * existingMOTB->GetOffset() + tran->GetOffset();
    tran->SetMatrix(newMatrix);
    tran->SetOffset(newOffset);
    }

  // Now, the transform tran should hold our matrix and offset
  SetMovingTransform(tran->GetMatrix(), tran->GetOffset());

  // Update our parameters
  this->UpdateManualParametersFromWrapper(true, false);
}


void RegistrationModel::SaveTransform(const char *filename, TransformFormat format)
{
  // Save based on the transform type
  if(format == FORMAT_C3D)
    {
    AffineTransformHelper::WriteAsRASMatrix(
          this->GetMovingLayerWrapper()->GetITKTransform(), filename);
    }
  else // (format == FORMAT_ITK)
    {
    AffineTransformHelper::WriteAsITKTransform(
          this->GetMovingLayerWrapper()->GetITKTransform(), filename);
    }

  // Update the history
  this->GetParent()->GetSystemInterface()
      ->GetHistoryManager()->UpdateHistory("AffineTransform", filename, true);
}

const RegistrationModel::MetricLog &
RegistrationModel::GetRegistrationMetricLog() const
{
  // Get the complete metric report
  return m_GreedyAPI->GetMetricLog();
}

void RegistrationModel::OnDialogClosed()
{
  // Don't leave the interactive mode on
  if(m_InteractiveToolModel->GetValue())
    m_InteractiveToolModel->SetValue(false);
}

void RegistrationModel
::ResliceMovingImage(InterpolationMethod method)
{
  ImageWrapperBase *moving = this->GetMovingLayerWrapper();
  assert(moving);

  // We can take advantage of existing facilities for interpolation and reslicing
  // in the ImageWrapper class. The transform is defined relative to the main
  // image, so reslice onto the main image's grid, even when the reference
  // space (the active segmentation) has a different one.
  ImageWrapperBase *main = m_Driver->GetCurrentImageData()->GetMain();
  SNAPSegmentationROISettings roi;
  roi.SetInterpolationMethod(method);
  roi.SetROI(main->GetBufferedRegion());
  SmartPtr<ImageWrapperBase> reslice =
      moving->ExtractROI4D(roi, m_Parent->GetProgressCommand(), main->GetImageBase());

  // Give it a nickname
  reslice->SetCustomNickname(std::string("resliced ") + moving->GetNickname());

  // This wrapper can now be added to the main list of wrappers
  m_Driver->AddDerivedOverlayImage(moving, reslice, true);
}

bool RegistrationModel::CheckState(RegistrationModel::UIState state)
{
  switch(state)
    {
    case UIF_MOVING_SELECTION_AVAILABLE:
      return m_Driver->GetIRISImageData()->IsMainLoaded();
    case UIF_MOVING_SELECTED:
      return m_MovingLayerId != NOID;
    case UIF_FREE_ROTATION_MODE:
      return this->GetFreeRotationMode();
    case UIF_REGISTRATION_MODE:
      return !this->GetFreeRotationMode();
    default:
      return false;
    }
}

void RegistrationModel::SetParentModel(GlobalUIModel *model)
{
  m_Parent = model;
  m_Driver = model->GetDriver();

  // Layer changes require a lot of things to be reset
  Rebroadcast(m_Driver, LayerChangeEvent(), ModelUpdateEvent());
  Rebroadcast(m_Driver, LayerChangeEvent(), StateMachineChangeEvent());

  // Changes to layers also affect state
  Rebroadcast(m_Driver, WrapperChangeEvent(), ModelUpdateEvent());

  // Interactive mode tool model is just a wrapper around the toolbar mode
  m_InteractiveToolModel->RebroadcastFromSourceProperty(
        m_Driver->GetGlobalState()->GetToolbarModeModel());

  // Load persisted pTVreg settings from SystemInterface.
  this->LoadPTVregSettings();
}

void RegistrationModel::OnUpdate()
{
  bool main_changed = this->m_EventBucket->HasEvent(MainImageDimensionsChangeEvent());
  bool layers_changed = this->m_EventBucket->HasEvent(LayerChangeEvent());
  bool wrapper_updated = this->m_EventBucket->HasEvent(WrapperChangeEvent());
  bool free_rotation_mode_changed = this->m_EventBucket->HasEvent(ValueChangedEvent(), m_FreeRotationModeModel);

  // Check for changes in the active layers
  if(layers_changed || free_rotation_mode_changed)
    {
    // Check if the active layer is still available
    auto role = this->GetFreeRotationMode() ? MAIN_ROLE : OVERLAY_ROLE;
    if(!m_Driver->GetCurrentImageData()->FindLayer(m_MovingLayerId, false, role))
      {
      // Set the moving layer ID to the first available overlay
      LayerIterator it = m_Driver->GetCurrentImageData()->GetLayers(role);
      m_MovingLayerId = it.IsAtEnd() ? NOID : it.GetLayer()->GetUniqueId();
      }
    }

  if(free_rotation_mode_changed)
    {
    // Changed free rotation mode. We should reset the transforms on all layers to identity
    AffineTransform::Pointer identity = MakeIdentityTransform();
    auto *cid = m_Driver->GetCurrentImageData();
    for(auto it = cid->GetLayers(ALL_ROLES); !it.IsAtEnd(); ++it)
        it.GetLayer()->SetITKTransform(it.GetLayer()->GetReferenceSpace(), identity);
    }

  // Specifically for when the main image changes
  if(main_changed)
    {
    // Reset the center of rotation to the image center
    this->ResetOnMainImageChange();
    }

  // If there is a wrapper update, update the transform parameters
  if(wrapper_updated || layers_changed || free_rotation_mode_changed)
    {
    // This will update the cached parameters
    this->UpdateManualParametersFromWrapper(true, false);
    }
}

void RegistrationModel::SetCenterOfRotationToCursor()
{
  this->SetRotationCenter(m_Driver->GetCursorPosition());
}

void RegistrationModel::ResetTransformToIdentity()
{
  ITKMatrixType matrix;
  ITKVectorType offset;

  matrix.SetIdentity();
  offset.Fill(0.0);

  // Reset the flips
  this->m_ManualParam.Flip.fill(0);
  this->ClearDeformation();
  this->SetMovingTransform(matrix, offset);
}

void RegistrationModel::MatchImageCenters()
{
  // Set the transforms so that the center voxels of the two images are matched
  ImageWrapperBase *layer = this->GetMovingLayerWrapper();
  assert(layer);

  // Get the reference space - should match main image
  ImageWrapperBase::ImageBaseType *refspc = layer->GetReferenceSpace();
  ImageWrapperBase::ImageBaseType *movspc = layer->GetImageBase();


  // Compute the world coordinates of the image centers
  itk::Index<3> ciRef, ciMov;
  for(int d = 0; d < 3; d++)
    {
    ciRef[d] = refspc->GetLargestPossibleRegion().GetSize()[d] / 2;
    ciMov[d] = movspc->GetLargestPossibleRegion().GetSize()[d] / 2;
    }

  // Get the rotation center in world coordinates
  itk::Point<double, 3> cpRef, cpMov;
  refspc->TransformIndexToPhysicalPoint(ciRef, cpRef);
  movspc->TransformIndexToPhysicalPoint(ciMov, cpMov);

  // Translation should take cpRef to cpMov
  ITKMatrixType matrix;
  ITKVectorType offset;
  this->GetMovingTransform(matrix, offset);

  offset = cpMov - matrix * cpRef;

  this->SetMovingTransform(matrix, offset);
}



bool RegistrationModel::GetMovingLayerValueAndRange(unsigned long &value, RegistrationModel::LayerSelectionDomain *range)
{
  // This is disabled if in free rotation mode
  if(this->GetFreeRotationMode())
    return false;

  // There must be at least one overlay layer
  LayerIterator it = m_Driver->GetCurrentImageData()->GetLayers(OVERLAY_ROLE);
  if(it.IsAtEnd())
    return false;

  // Return the active ID
  value = m_MovingLayerId;

  // Compute the range of IDs
  if(range)
    {
    range->clear();
    for(; !it.IsAtEnd(); ++it)
      {
      (*range)[it.GetLayer()->GetUniqueId()] = it.GetLayer()->GetNickname();
      }
    }

  return true;
}

void RegistrationModel::SetMovingLayerValue(unsigned long value)
{
  // Set the layer id
  m_MovingLayerId = value;

  // Update the cache
  this->UpdateManualParametersFromWrapper(true, false);

  // Fire a state change
  this->InvokeEvent(StateMachineChangeEvent());
}

bool RegistrationModel::GetInteractiveToolValue(bool &value)
{
  value = (m_Parent->GetGlobalState()->GetToolbarMode() == REGISTRATION_MODE);
  return true;
}

void RegistrationModel::SetInteractiveToolValue(bool value)
{
  if(value)
    m_Parent->GetGlobalState()->SetToolbarMode(REGISTRATION_MODE);
  else
    m_Parent->GetGlobalState()->SetToolbarMode(CROSSHAIRS_MODE);
}

bool RegistrationModel::GetEulerAnglesValueAndRange(Vector3d &value, NumericValueRange<Vector3d> *range)
{
  // Make sure that the manual parameters are valid
  if(m_ManualParam.LayerID == NOID)
    return false;

  // Assign the value trivially
  value = m_ManualParam.EulerAngles * (180.0 / vnl_math::pi);

  // Handle the range
  if(range)
    {
    range->Set(Vector3d(-180.0, -180.0, -180.0),
               Vector3d(+180.0, +180.0, +180.0),
               Vector3d(0.1, 0.1, 0.1));
    }
  return true;
}

void RegistrationModel::SetEulerAnglesValue(Vector3d value)
{
  // Update the euler angles from the widget
  m_ManualParam.EulerAngles = value * (vnl_math::pi / 180.0);

  // Update the transform using the euler angles
  this->UpdateWrapperFromManualParameters();
}

bool RegistrationModel::GetTranslationValueAndRange(Vector3d &value, NumericValueRange<Vector3d> *range)
{
  // Make sure that the manual parameters are valid
  if(m_ManualParam.LayerID == NOID)
    return false;

  // Assign the value trivially
  value = m_ManualParam.Translation;

  // Handle the range
  if(range)
    {
    *range = m_ManualParam.TranslationRange;
    }
  return true;

}

void RegistrationModel::SetTranslationValue(Vector3d value)
{
  // Update the translation vector
  m_ManualParam.Translation = value;

  // Update the transform
  this->UpdateWrapperFromManualParameters();
}

bool RegistrationModel::GetScalingValueAndRange(Vector3d &value, NumericValueRange<Vector3d> *range)
{
  // Make sure that the manual parameters are valid
  if(m_ManualParam.LayerID == NOID)
    return false;

  // Assign the value trivially
  value = m_ManualParam.Scaling;

  // Handle the range
  if(range)
    {
    range->Set(Vector3d(0.01, 0.01, 0.01), Vector3d(100.0, 100.0, 100.0), Vector3d(0.01, 0.01, 0.01));
    }
  return true;
}

void RegistrationModel::SetScalingValue(Vector3d value)
{
  // Update the translation vector
  m_ManualParam.Scaling = value;

  // Update the transform
  this->UpdateWrapperFromManualParameters();
}

bool RegistrationModel::GetFlipValue(Vector3i &value)
{
  // Make sure that the manual parameters are valid
  if(m_ManualParam.LayerID == NOID)
    return false;

  // Assign the value trivially
  value = m_ManualParam.Flip;

  return true;
}

void RegistrationModel::SetFlipValue(Vector3i value)
{
  // Update the flips
  m_ManualParam.Flip = value;

  // Update the transform
  this->UpdateWrapperFromManualParameters();
}

bool RegistrationModel::GetLogScalingValueAndRange(Vector3d &value, NumericValueRange<Vector3d> *range)
{
  // Make sure that the manual parameters are valid
  if(m_ManualParam.LayerID == NOID)
    return false;

  // Assign the value trivially
  for(int i = 0; i < 3; i++)
    value[i] = log10(m_ManualParam.Scaling[i]);

  // Handle the range
  if(range)
    {
    range->Set(Vector3d(-1., -1., -1.), Vector3d(1., 1., 1.), Vector3d(0.01, 0.01, 0.01));
    }
  return true;
}

void RegistrationModel::SetLogScalingValue(Vector3d value)
{
  // Update the translation vector
  for(int i = 0; i < 3; i++)
    m_ManualParam.Scaling[i] = pow(10.0, value[i]);

  // Update the transform
  this->UpdateWrapperFromManualParameters();
}

bool RegistrationModel::GetCoarsestResolutionLevelValueAndRange(
    int &value, ResolutionLevelDomain *domain)
{
  // Is there a moving image?
  if(!this->GetMovingLayerWrapper())
    return false;

  value = m_CoarsestResolutionLevel;
  if(domain)
    *domain = m_ResolutionLevelDomain;

  return true;
}

void RegistrationModel::SetCoarsestResolutionLevelValue(int value)
{
  m_CoarsestResolutionLevel = value;
  if(m_FinestResolutionLevel > value)
    {
    m_FinestResolutionLevelModel->SetValue(value);
    this->InvokeEvent(ModelUpdateEvent());
    }
}

bool RegistrationModel::GetFinestResolutionLevelValueAndRange(
    int &value, ResolutionLevelDomain *domain)
{
  // Is there a moving image?
  if(!this->GetMovingLayerWrapper())
    return false;

  value = m_FinestResolutionLevel;
  if(domain)
    *domain = m_ResolutionLevelDomain;

  return true;
}

void RegistrationModel::SetFinestResolutionLevelValue(int value)
{
  m_FinestResolutionLevel = value;
  if(m_CoarsestResolutionLevel < value)
    {
    m_CoarsestResolutionLevelModel->SetValue(value);
    this->InvokeEvent(ModelUpdateEvent());
    }
  }

void RegistrationModel::IterationCallback(const itk::Object *object, const itk::EventObject &event)
{
  // Get the transform parameters
  typedef itk::MatrixOffsetTransformBase<double, 3, 3> TransformType;
  const TransformType *tran = dynamic_cast<const TransformType *>(object);

  // Apply the transform
  this->SetMovingTransform(tran->GetMatrix(), tran->GetOffset());

  // Update the last metric value
  const GreedyAPI::MetricLogType &metric_log = m_GreedyAPI->GetMetricLog();
  if(metric_log.size())
    {
    const std::vector<MultiComponentMetricReport> &last_log = metric_log.back();
    if(last_log.size())
      m_LastMetricValueModel->SetValue(last_log.back().TotalPerPixelMetric);
    }

  // Fire the iteration command - this is to force the GUI to process events, instead of
  // just putting the above ModelUpdateEvent() into a bucket
  if(m_IterationCommand)
    m_IterationCommand->Execute(object, event);
}





// =====================================================================
// Deformable registration (pTVreg) implementation
// =====================================================================

#include "ImageIODelegates.h"        // IRISWarningList

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QLabel>
#include <QProcess>
#include <QProcessEnvironment>
#include <QProgressBar>
#include <QStandardPaths>
#include <QStringList>
#include <QTemporaryDir>
#include <QTextStream>
#include <QDateTime>
#include <QRegularExpression>

#include "QProcessOutputTextWidget.h"

#ifdef Q_OS_UNIX
#  include <signal.h>
#  include <sys/types.h>
#endif

namespace
{
constexpr const char *kPTVregPythonKey = "PTVreg.PythonInterpreter";
constexpr const char *kPreviewNickname = "pTVreg preview";
constexpr const char *kAdoptedNickname = "pTVreg warped (adopted)";
constexpr const char *kSettingsFolder  = "PTVreg.Settings";
}

// =====================================================================
// PTVregSettings
// =====================================================================

PTVregSettings::PTVregSettings()
{
  this->ResetToDefaults();
}

void PTVregSettings::ResetToDefaults()
{
  // Defaults chosen to match the reference MATLAB pipeline
  // (pTVreg/matlab/examples_ptv/COPD_final.m) and the paper
  // "Isotropic Total Variation Regularization of Displacements in
  // Parametric Image Registration".
  gridSpacing         = 4;      // COPD_final.m: opts.grid_spacing = [4,4,4]
  scaleFactor         = 1.0;
  iterations          = "80";   // COPD_final.m: opts.max_iters = 80
  lambdaReg           = "0.11"; // COPD_final.m: opts.isoTV = 0.11

  metric              = "lcc";  // paper: LCC image metric
  metricParam         = 2.1;    // COPD_final.m: opts.metric_param = 2.1

  vfcRadius           = 15.0;
  vfcBeta             = 2.0;
  vfcSignInvariant    = false;
  vfcNormalize        = false;

  lambdaJac           = 0.0;
  dvfEpsilon          = 0.1;
  borderMask          = 5;
  useClip             = false;
  clipMin             = 0.0;
  clipMax             = 1.0;

  diceWeight          = 0.5;
  fixedLabelsLayerId  = 0;
  movingLabelsLayerId = 0;
}

static QStringList _split_number_list(const QString &s)
{
  QStringList out;
  const QStringList tokens = s.split(
    QRegularExpression("[\\s,;]+"), Qt::SkipEmptyParts);
  for(const QString &t : tokens)
    if(!t.isEmpty())
      out << t;
  return out;
}

QStringList PTVregSettings::ToCliArguments(
    const LabelPathResolver &resolver) const
{
  QStringList args;

  args << "--spacing"     << QString::number(gridSpacing);
  args << "--scale_factor"<< QString::number(scaleFactor, 'g', 6);

  QStringList iters = _split_number_list(iterations);
  if(!iters.isEmpty())
    {
    args << "--iterations";
    for(const QString &v : iters) args << v;
    }

  QStringList lambdas = _split_number_list(lambdaReg);
  if(!lambdas.isEmpty())
    {
    args << "--lambda_reg";
    for(const QString &v : lambdas) args << v;
    }

  args << "--metric"      << metric;
  args << "--metric_param"<< QString::number(metricParam, 'g', 6);
  args << "--border_mask" << QString::number(borderMask);
  args << "--lambda_jac"  << QString::number(lambdaJac,  'g', 6);
  args << "--dvf_epsilon" << QString::number(dvfEpsilon, 'g', 6);

  if(useClip)
    {
    args << "--clip"
         << QString::number(clipMin, 'g', 6)
         << QString::number(clipMax, 'g', 6);
    }

  // VFC parameters — only passed when the metric is actually VFC. Emitting
  // them for LCC/SSD/etc. is harmless (cli_snap.py ignores them) but clutters
  // the log and creates a false coupling.
  if(metric == "vfc")
    {
    args << "--vfc-radius" << QString::number(vfcRadius, 'g', 6);
    args << "--vfc-beta"   << QString::number(vfcBeta,   'g', 6);
    if(vfcSignInvariant) args << "--vfc-sign-invariant";
    if(vfcNormalize)     args << "--vfc-normalize";
    }

  // Label-guided soft-Dice — only meaningful when both label layers are
  // provided. Skip the --dice-weight noise otherwise.
  if(fixedLabelsLayerId && movingLabelsLayerId && resolver)
    {
    QString pathF = resolver(fixedLabelsLayerId);
    QString pathM = resolver(movingLabelsLayerId);
    if(!pathF.isEmpty() && !pathM.isEmpty())
      {
      args << "--dice-weight" << QString::number(diceWeight, 'g', 6);
      args << "--fixed-labels"  << pathF;
      args << "--moving-labels" << pathM;
      }
    }

  return args;
}

void PTVregSettings::SaveToRegistry(Registry &out) const
{
  out["GridSpacing"]         << gridSpacing;
  out["ScaleFactor"]         << scaleFactor;
  out["Iterations"]          << iterations.toStdString();
  out["LambdaReg"]           << lambdaReg.toStdString();

  out["Metric"]              << metric.toStdString();
  out["MetricParam"]         << metricParam;

  out["VfcRadius"]           << vfcRadius;
  out["VfcBeta"]             << vfcBeta;
  out["VfcSignInvariant"]    << vfcSignInvariant;
  out["VfcNormalize"]        << vfcNormalize;

  out["LambdaJac"]           << lambdaJac;
  out["DvfEpsilon"]          << dvfEpsilon;
  out["BorderMask"]          << borderMask;
  out["UseClip"]             << useClip;
  out["ClipMin"]             << clipMin;
  out["ClipMax"]             << clipMax;

  out["DiceWeight"]          << diceWeight;
  out["FixedLabelsLayerId"]  << (int)fixedLabelsLayerId;
  out["MovingLabelsLayerId"] << (int)movingLabelsLayerId;
}

void PTVregSettings::LoadFromRegistry(Registry &in)
{
  gridSpacing         = in["GridSpacing"][gridSpacing];
  scaleFactor         = in["ScaleFactor"][scaleFactor];
  iterations          = QString::fromStdString(
                          in["Iterations"][iterations.toStdString()]);
  lambdaReg           = QString::fromStdString(
                          in["LambdaReg"][lambdaReg.toStdString()]);

  metric              = QString::fromStdString(
                          in["Metric"][metric.toStdString()]);
  metricParam         = in["MetricParam"][metricParam];

  vfcRadius           = in["VfcRadius"][vfcRadius];
  vfcBeta             = in["VfcBeta"][vfcBeta];
  vfcSignInvariant    = in["VfcSignInvariant"][vfcSignInvariant];
  vfcNormalize        = in["VfcNormalize"][vfcNormalize];

  lambdaJac           = in["LambdaJac"][lambdaJac];
  dvfEpsilon          = in["DvfEpsilon"][dvfEpsilon];
  borderMask          = in["BorderMask"][borderMask];
  useClip             = in["UseClip"][useClip];
  clipMin             = in["ClipMin"][clipMin];
  clipMax             = in["ClipMax"][clipMax];

  diceWeight          = in["DiceWeight"][diceWeight];
  fixedLabelsLayerId  = (unsigned long) in["FixedLabelsLayerId"][
                          (int)fixedLabelsLayerId];
  movingLabelsLayerId = (unsigned long) in["MovingLabelsLayerId"][
                          (int)movingLabelsLayerId];
}

QString PTVregSettings::ToSummaryString() const
{
  return QString(
    "Metric: %1 (param=%2) | Spacing: %3vx | Scale: %4 | λ=%5 | Iters: %6")
    .arg(metric.toUpper())
    .arg(metricParam, 0, 'g', 3)
    .arg(gridSpacing)
    .arg(scaleFactor, 0, 'g', 3)
    .arg(lambdaReg)
    .arg(iterations);
}

QString RegistrationModel::GetPythonInterpreterPath() const
{
  if(!m_PythonInterpreterPath.isEmpty())
    return m_PythonInterpreterPath;
  // Fall back to persisted preference.
  if(m_Parent)
    {
    SystemInterface *si = m_Parent->GetSystemInterface();
    if(si && si->HasEntry(Registry::Key(kPTVregPythonKey)))
      return QString::fromStdString((*si)[kPTVregPythonKey][""]);
    }
  return QString();
}

void RegistrationModel::SetPythonInterpreterPath(const QString &path)
{
  m_PythonInterpreterPath = path;
  if(m_Parent)
    {
    SystemInterface *si = m_Parent->GetSystemInterface();
    if(si)
      (*si)[kPTVregPythonKey] << path.toStdString();
    }
}

QString RegistrationModel::AutodetectPythonInterpreter() const
{
  // Build an ordered list of candidate interpreters; probe each with
  // `python -c "import pTVreg"` and stop at the first that succeeds. This
  // saves users the tedium of hunting down their venv on first launch.
  QStringList candidates;

  QByteArray envVenv = qgetenv("SNAP_PTVREG_VENV");
  if(!envVenv.isEmpty())
    candidates << QDir(QString::fromLocal8Bit(envVenv))
                    .filePath("bin/python");

  QString home = QDir::homePath();
  candidates
    << QDir(home).filePath(".venvs/ptvreg/bin/python")
    << QDir(home).filePath(".venvs/pTVreg/bin/python")
    << QDir(home).filePath("venv/bin/python")
    << "python3"
    << "python";

  auto pTVregImports = [](const QString &py) {
    if(py.isEmpty()) return false;
    QProcess p;
    p.start(py, QStringList() << "-c" << "import pTVreg");
    if(!p.waitForFinished(3000)) return false;
    return p.exitStatus() == QProcess::NormalExit && p.exitCode() == 0;
  };

  for(const QString &c : candidates)
    {
    if(c.contains('/') && !QFileInfo::exists(c))
      continue;
    if(pTVregImports(c))
      return c;
    }
  return QString();
}

QString RegistrationModel::PreflightDeformableRun() const
{
  QStringList warnings;

  ImageWrapperBase *fixed  = m_Driver ?
    m_Driver->GetCurrentImageData()->GetMain() : NULL;
  ImageWrapperBase *moving = const_cast<RegistrationModel*>(this)
                               ->GetMovingLayerWrapper();

  if(!fixed || !moving)
    return QStringLiteral(
      "No moving image selected, or no fixed image loaded.");

  // Grid spacing sanity vs image size — coarsest pyramid level needs at
  // least a handful of control points per axis for LBFGS to see any signal.
  auto sz = fixed->GetSize();
  const int gs = std::max(1, m_PTVregSettings.gridSpacing);
  const double scale = std::max(1e-3, m_PTVregSettings.scaleFactor);
  int minDim = std::min({(int)sz[0], (int)sz[1], (int)sz[2]});
  int minScaled = std::max(1, int(minDim * scale));

  if(minScaled < 32)
    warnings << QString(
      "After the --scale_factor=%1 downsample the shortest image axis has "
      "only %2 voxels. Consider a larger scale factor.")
      .arg(scale, 0, 'g', 3).arg(minScaled);

  if(minDim / gs < 4)
    warnings << QString(
      "Grid spacing %1 is very fine for an image with shortest axis %2 "
      "voxels (fewer than 4 control cells across). Consider a larger "
      "grid spacing.").arg(gs).arg(minDim);

  // Metric vs modality heuristic — if fixed and moving have very different
  // intensity ranges, SSD is inappropriate. We do not know modalities
  // directly, but if the intensity ranges disagree strongly, warn.
  double fmin = fixed->GetImageMinAsDouble();
  double fmax = fixed->GetImageMaxAsDouble();
  double mmin = moving->GetImageMinAsDouble();
  double mmax = moving->GetImageMaxAsDouble();
  double frange = fmax - fmin, mrange = mmax - mmin;
  if(m_PTVregSettings.metric == "ssd" &&
     std::max(frange, mrange) > 3.0 * std::max(1e-3, std::min(frange, mrange)))
    warnings << "SSD metric selected but fixed and moving intensity ranges "
                "differ significantly. Consider LCC for multi-modal or "
                "differently-normalised data.";

  // Dice weight requested but no labels resolved.
  if(m_PTVregSettings.diceWeight > 0.0 &&
     (m_PTVregSettings.fixedLabelsLayerId == 0 ||
      m_PTVregSettings.movingLabelsLayerId == 0))
    warnings << "Dice weight is non-zero but fixed or moving label layer is "
                "not selected in pTVreg Settings. The Dice term will be "
                "silently ignored.";

  return warnings.join("\n");
}

PTVregSettings &RegistrationModel::GetPTVregSettings()
{
  return m_PTVregSettings;
}

const PTVregSettings &RegistrationModel::GetPTVregSettings() const
{
  return m_PTVregSettings;
}

void RegistrationModel::LoadPTVregSettings()
{
  if(!m_Parent) return;
  SystemInterface *si = m_Parent->GetSystemInterface();
  if(!si) return;
  Registry &folder = si->Folder(kSettingsFolder);
  m_PTVregSettings.LoadFromRegistry(folder);
}

void RegistrationModel::SavePTVregSettings()
{
  if(!m_Parent) return;
  SystemInterface *si = m_Parent->GetSystemInterface();
  if(!si) return;
  Registry &folder = si->Folder(kSettingsFolder);
  m_PTVregSettings.SaveToRegistry(folder);
}

QString RegistrationModel::ResolvePTVregScriptPath() const
{
  // 1. Environment override.
  QByteArray envDir = qgetenv("SNAP_PTVREG_DIR");
  if(!envDir.isEmpty())
    {
    QString candidate =
      QDir(QString::fromLocal8Bit(envDir)).filePath("pTVreg/cli_snap.py");
    if(QFileInfo::exists(candidate))
      return candidate;
    }

  // 2. Alongside the executable (bundle layout).
  QDir appDir(QCoreApplication::applicationDirPath());
  QStringList relative = {
    "pTVreg/pTVreg/cli_snap.py",
    "../lib/snap-4.4.0/pTVreg/pTVreg/cli_snap.py",
    "../share/pTVreg/pTVreg/cli_snap.py"
  };
  for(const QString &rel : relative)
    {
    QString c = appDir.filePath(rel);
    if(QFileInfo::exists(c))
      return QFileInfo(c).absoluteFilePath();
    }

  // 3. Source-tree path (development).
  QDir src(QCoreApplication::applicationDirPath());
  for(int i = 0; i < 5; ++i)
    {
    QString c = src.filePath("pTVreg/pTVreg/cli_snap.py");
    if(QFileInfo::exists(c))
      return QFileInfo(c).absoluteFilePath();
    if(!src.cdUp()) break;
    }

  return QString();
}

bool RegistrationModel::VerifyPythonEnvironment(QString &errMsg) const
{
  QString py = this->GetPythonInterpreterPath();
  if(py.isEmpty())
    {
    errMsg = "No Python interpreter configured for pTVreg.";
    return false;
    }
  if(!QFileInfo::exists(py))
    {
    errMsg = QString("Interpreter not found: %1").arg(py);
    return false;
    }

  QProcess check;
  check.start(py, QStringList() << "-c" << "import pTVreg");
  if(!check.waitForFinished(5000))
    {
    errMsg = "Interpreter probe timed out.";
    return false;
    }
  if(check.exitStatus() != QProcess::NormalExit || check.exitCode() != 0)
    {
    errMsg = QString("pTVreg import failed: %1")
               .arg(QString::fromLocal8Bit(check.readAllStandardError()).trimmed());
    return false;
    }
  errMsg.clear();
  return true;
}

QString RegistrationModel::GetDeformableMetricCliName() const
{
  switch(m_SimilarityMetricModel->GetValue())
    {
    case NCC: return "lcc";
    case SSD: return "ssd";
    case NMI: return "nuclear"; // closest analogue in pTVreg
    default:  return "lcc";
    }
}

bool RegistrationModel::ExportImagesForDeformable(const QString &tempDir,
                                                  QString &fixedPath,
                                                  QString &movingPath,
                                                  QString &maskPath)
{
  ImageWrapperBase *fixed  = m_Driver->GetCurrentImageData()->GetMain();
  ImageWrapperBase *moving = this->GetMovingLayerWrapper();
  if(!fixed || !moving)
    return false;

  // Store layer identifiers rather than raw pointers so we survive layer
  // deletion mid-run.
  m_DeformableFixedLayerId  = fixed->GetUniqueId();
  m_DeformableMovingLayerId = moving->GetUniqueId();

  fixedPath  = QDir(tempDir).filePath("fixed.nii.gz");
  movingPath = QDir(tempDir).filePath("moving.nii.gz");
  maskPath.clear();

  try
    {
    Registry writerHints;
    fixed->WriteToFile(fixedPath.toLocal8Bit().constData(), writerHints);
    moving->WriteToFile(movingPath.toLocal8Bit().constData(), writerHints);

    if(this->GetUseSegmentationAsMask())
      {
      ImageWrapperBase *seg = m_Driver->GetSelectedSegmentationLayer();
      if(seg)
        {
        maskPath = QDir(tempDir).filePath("mask.nii.gz");
        seg->WriteToFile(maskPath.toLocal8Bit().constData(), writerHints);
        }
      }
    }
  catch(std::exception &exc)
    {
    if(m_DeformableLogWidget)
      m_DeformableLogWidget->appendPlainText(
        QString("[SNAP] Failed to write inputs: %1").arg(exc.what()));
    return false;
    }
  return true;
}

void RegistrationModel::RunDeformableRegistration(QProcessOutputTextWidget *log,
                                                   QLabel *statusLine,
                                                   QProgressBar *bar,
                                                   bool livePreviewPerIter,
                                                   int  livePreviewIterStep)
{
  if(m_DeformableProcess && m_DeformableProcess->state() != QProcess::NotRunning)
    return;

  m_DeformableLogWidget   = log;
  m_DeformableStatusLabel = statusLine;
  m_DeformableProgressBar = bar;
  m_DeformableStdoutBuffer.clear();
  m_DeformableNumLevels = 0;
  m_DeformableSawDone = false;
  m_DeformableLastError.clear();
  m_DeformableFinalWarpedPath.clear();
  m_DeformableWarpFieldPath.clear();

  auto setStatus = [statusLine](const QString &t) {
    if(statusLine) statusLine->setText(t);
  };

  setStatus("Preparing deformable registration...");
  if(bar) { bar->setRange(0, 0); bar->setVisible(true); }

  // Verify Python.
  QString errMsg;
  if(!this->VerifyPythonEnvironment(errMsg))
    {
    setStatus(QString("Python check failed: %1").arg(errMsg));
    if(log) log->appendPlainText(QString("[SNAP] %1").arg(errMsg));
    return;
    }

  // Locate the script.
  QString script = this->ResolvePTVregScriptPath();
  if(script.isEmpty())
    {
    setStatus("cli_snap.py not found (set SNAP_PTVREG_DIR or install pTVreg).");
    if(log) log->appendPlainText("[SNAP] cli_snap.py could not be located.");
    return;
    }

  // Build temp working dir via QTemporaryDir so it is removed automatically
  // when this object goes away (or when a new run starts, since we reset
  // the unique_ptr).
  m_DeformableTempDirObj = std::make_unique<QTemporaryDir>(
    QDir(QDir::tempPath()).filePath("snap_ptvreg_XXXXXX"));
  if(!m_DeformableTempDirObj->isValid())
    {
    setStatus("Failed to create working directory.");
    if(log) log->appendPlainText("[SNAP] Cannot create temp dir.");
    return;
    }
  m_DeformableTempDir = m_DeformableTempDirObj->path();

  QString fixedPath, movingPath, maskPath;
  if(!this->ExportImagesForDeformable(m_DeformableTempDir, fixedPath, movingPath, maskPath))
    {
    setStatus("Failed to export images for pTVreg.");
    return;
    }

  QString warpedOut = QDir(m_DeformableTempDir).filePath("warped.nii.gz");
  QString warpOut   = QDir(m_DeformableTempDir).filePath("warpfield.nii.gz");
  QString previewDir = QDir(m_DeformableTempDir).filePath("previews");
  QDir().mkpath(previewDir);

  QStringList args;
  args << script;
  args << "-f" << fixedPath;
  args << "-m" << movingPath;
  args << "-o" << warpedOut;
  args << "-w" << warpOut;
  args << "--snap-preview-dir" << previewDir;
  if(!maskPath.isEmpty())
    args << "--fixed_mask" << maskPath;
  if(livePreviewPerIter && livePreviewIterStep > 0)
    args << "--snap-every-iter" << QString::number(livePreviewIterStep);

  // Resolver that exports a label wrapper (identified by unique id) to a
  // NIfTI file inside the temp dir. Returns "" if the id could not be
  // resolved.
  auto labelResolver = [&](unsigned long uid) -> QString {
    if(!uid || !m_Driver) return QString();
    ImageWrapperBase *w =
      m_Driver->GetCurrentImageData()->FindLayer(uid, false, ALL_ROLES);
    if(!w) return QString();
    QString out = QDir(m_DeformableTempDir).filePath(
      QString("labels_%1.nii.gz").arg(uid));
    try
      {
      Registry hints;
      w->WriteToFile(out.toLocal8Bit().constData(), hints);
      }
    catch(std::exception &exc)
      {
      if(m_DeformableLogWidget)
        m_DeformableLogWidget->appendPlainText(
          QString("[SNAP] Failed to write label layer %1: %2")
            .arg(uid).arg(exc.what()));
      return QString();
      }
    return out;
  };

  // Append all user-configurable CLI arguments.
  args += m_PTVregSettings.ToCliArguments(labelResolver);

  QString py = this->GetPythonInterpreterPath();
  if(log)
    {
    log->appendPlainText(QString("[SNAP] Working directory: %1").arg(m_DeformableTempDir));
    log->appendPlainText(QString("[SNAP] %1 %2").arg(py, args.join(QChar(' '))));
    }

  m_DeformableProcess = new QProcess();
  QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
  env.insert("PYTHONUNBUFFERED", "1");
  m_DeformableProcess->setProcessEnvironment(env);
  m_DeformableProcess->setProgram(py);
  m_DeformableProcess->setArguments(args);
  m_DeformableProcess->setProcessChannelMode(QProcess::SeparateChannels);

  setStatus("Running deformable registration...");
  m_DeformableProcess->start();
}

void RegistrationModel::CancelDeformableRegistration()
{
  if(!m_DeformableProcess) return;
  if(m_DeformableProcess->state() == QProcess::NotRunning) return;

  if(m_DeformableStatusLabel)
    m_DeformableStatusLabel->setText("Terminating pTVreg...");

  // SIGINT gives Python a chance to clean up torch tensors & release the
  // CUDA context so the next run does not OOM. Fall through to terminate()
  // then kill() if the process ignores it.
#ifdef Q_OS_UNIX
  qint64 pid = m_DeformableProcess->processId();
  if(pid > 0)
    ::kill(static_cast<pid_t>(pid), SIGINT);
  if(!m_DeformableProcess->waitForFinished(2000))
    {
    m_DeformableProcess->terminate();
    if(!m_DeformableProcess->waitForFinished(2000))
      m_DeformableProcess->kill();
    }
#else
  m_DeformableProcess->terminate();
  if(!m_DeformableProcess->waitForFinished(3000))
    m_DeformableProcess->kill();
#endif
}

bool RegistrationModel::IsDeformableRegistrationRunning() const
{
  return m_DeformableProcess &&
         m_DeformableProcess->state() != QProcess::NotRunning;
}

QProcess *RegistrationModel::GetDeformableProcess() const
{
  return m_DeformableProcess;
}

bool RegistrationModel::HasDeformablePreview() const
{
  if(m_DeformablePreviewLayerId == 0 || !m_Driver) return false;
  return m_Driver->GetCurrentImageData()->FindLayer(
    m_DeformablePreviewLayerId, false, ALL_ROLES) != NULL;
}

void RegistrationModel::HandleDeformableStdout(const QByteArray &chunk)
{
  m_DeformableStdoutBuffer.append(chunk);

  while(true)
    {
    int nl = m_DeformableStdoutBuffer.indexOf('\n');
    if(nl < 0) break;
    QByteArray raw = m_DeformableStdoutBuffer.left(nl);
    m_DeformableStdoutBuffer.remove(0, nl + 1);

    QString line = QString::fromUtf8(raw).trimmed();
    if(line.isEmpty()) continue;

    if(!this->ProcessDeformableMarkerLine(line))
      {
      if(m_DeformableLogWidget)
        m_DeformableLogWidget->appendPlainText(line);
      }
    }
}

void RegistrationModel::HandleDeformableStderr(const QByteArray &chunk)
{
  if(m_DeformableLogWidget)
    m_DeformableLogWidget->appendPlainText(
      QString::fromUtf8(chunk));
}

void RegistrationModel::HandleDeformableFinished(int exitCode, int exitStatus)
{
  // Flush any remaining line-buffered stdout.
  if(!m_DeformableStdoutBuffer.isEmpty())
    {
    QString line = QString::fromUtf8(m_DeformableStdoutBuffer).trimmed();
    if(!line.isEmpty() && !this->ProcessDeformableMarkerLine(line))
      {
      if(m_DeformableLogWidget)
        m_DeformableLogWidget->appendPlainText(line);
      }
    m_DeformableStdoutBuffer.clear();
    }

  if(m_DeformableStatusLabel)
    {
    if(exitStatus == QProcess::NormalExit && exitCode == 0)
      m_DeformableStatusLabel->setText("Deformable registration finished.");
    else
      m_DeformableStatusLabel->setText(
        QString("pTVreg exited with code %1. Working dir: %2")
          .arg(exitCode).arg(m_DeformableTempDir));
    }
  if(m_DeformableProgressBar &&
     m_DeformableNumLevels > 0 &&
     exitStatus == QProcess::NormalExit && exitCode == 0)
    m_DeformableProgressBar->setValue(m_DeformableNumLevels);

  if(m_DeformableProcess)
    {
    m_DeformableProcess->deleteLater();
    m_DeformableProcess = NULL;
    }
}

bool RegistrationModel::ProcessDeformableMarkerLine(const QString &line)
{
  auto extract = [](const QString &s, const QString &key) -> QString
  {
    // Find ":key=" or first "key=" after the tag prefix.
    QRegularExpression re(QString("(?:^|:)%1=([^:]*)").arg(QRegularExpression::escape(key)));
    QRegularExpressionMatch m = re.match(s);
    if(m.hasMatch()) return m.captured(1);
    return QString();
  };

  if(line.startsWith("SNAP_META:"))
    {
    bool ok = false;
    int n = extract(line, "n_levels").toInt(&ok);
    if(ok && n > 0)
      {
      m_DeformableNumLevels = n;
      if(m_DeformableProgressBar)
        {
        m_DeformableProgressBar->setRange(0, n);
        m_DeformableProgressBar->setValue(0);
        }
      }
    QString dev = extract(line, "device");
    if(m_DeformableStatusLabel)
      m_DeformableStatusLabel->setText(
        QString("pTVreg running (levels=%1, device=%2)").arg(n).arg(dev));
    return true;
    }

  if(line.startsWith("SNAP_LEVEL_START:"))
    {
    int i = extract(line, "level").toInt();
    int it = extract(line, "iters").toInt();
    if(m_DeformableStatusLabel)
      m_DeformableStatusLabel->setText(
        QString("Level %1/%2 — starting %3 iterations")
          .arg(i + 1).arg(m_DeformableNumLevels).arg(it));
    return true;
    }

  if(line.startsWith("SNAP_ITER:"))
    {
    int i = extract(line, "level").toInt();
    int k = extract(line, "iter").toInt();
    QString m = extract(line, "metric");
    if(m_DeformableStatusLabel)
      m_DeformableStatusLabel->setText(
        QString("Level %1/%2 — iter %3 — metric %4")
          .arg(i + 1).arg(m_DeformableNumLevels).arg(k).arg(m));
    return true;
    }

  if(line.startsWith("SNAP_LEVEL_END:"))
    {
    int i = extract(line, "level").toInt();
    QString path = extract(line, "preview");
    if(!path.isEmpty())
      this->ApplyPreviewFromFile(path);
    if(m_DeformableProgressBar && m_DeformableNumLevels > 0)
      m_DeformableProgressBar->setValue(
        std::min(i + 1, m_DeformableNumLevels));
    if(m_DeformableStatusLabel)
      m_DeformableStatusLabel->setText(
        QString("Level %1/%2 complete — preview refreshed")
          .arg(i + 1).arg(m_DeformableNumLevels));
    return true;
    }

  if(line.startsWith("SNAP_DONE:"))
    {
    QString warpedPath = extract(line, "warped");
    QString warpPath   = extract(line, "warp");
    if(!warpedPath.isEmpty())
      {
      m_DeformableFinalWarpedPath = warpedPath;
      this->ApplyPreviewFromFile(warpedPath);
      }
    if(!warpPath.isEmpty())
      m_DeformableWarpFieldPath = warpPath;
    m_DeformableSawDone = true;
    if(m_DeformableStatusLabel)
      m_DeformableStatusLabel->setText("pTVreg finished. Preview is available.");
    return true;
    }

  if(line.startsWith("SNAP_STAGE:"))
    {
    // e.g. SNAP_STAGE:loading | SNAP_STAGE:pyramid | SNAP_STAGE:optimizing
    QString stage = line.mid(QStringLiteral("SNAP_STAGE:").length());
    if(m_DeformableStatusLabel)
      m_DeformableStatusLabel->setText(QString("pTVreg: %1").arg(stage));
    return true;
    }

  if(line.startsWith("SNAP_CONFIG:"))
    {
    // Echo the resolved run configuration into the log for the record.
    if(m_DeformableLogWidget)
      m_DeformableLogWidget->appendPlainText(
        QString("[pTVreg config] %1").arg(
          line.mid(QStringLiteral("SNAP_CONFIG:").length())));
    return true;
    }

  if(line.startsWith("SNAP_ERROR:"))
    {
    QString msg = line.mid(QStringLiteral("SNAP_ERROR:").length());
    m_DeformableLastError = msg;
    if(m_DeformableStatusLabel)
      m_DeformableStatusLabel->setText(QString("Error: %1").arg(msg));
    if(m_DeformableLogWidget)
      m_DeformableLogWidget->appendPlainText(QString("[pTVreg error] %1").arg(msg));
    return true;
    }

  return false;
}

void RegistrationModel::ApplyPreviewFromFile(const QString &path)
{
  if(!QFileInfo::exists(path) || !m_Driver)
    return;

  m_DeformableLastPreviewPath = path;

  // If a previous preview overlay is still around, unload it. This is
  // simpler and safer than a low-level in-place buffer swap and keeps the
  // layer-stack semantics clean.
  if(m_DeformablePreviewLayerId != 0)
    {
    ImageWrapperBase *w = m_Driver->GetCurrentImageData()->FindLayer(
      m_DeformablePreviewLayerId, false, ALL_ROLES);
    if(w)
      {
      try
        {
        m_Driver->UnloadOverlay(w);
        }
      catch(...) {}
      }
    m_DeformablePreviewLayerId = 0;
    }

  IRISWarningList wl;
  try
    {
    m_Driver->OpenImage(path.toLocal8Bit().constData(), OVERLAY_ROLE, wl);
    }
  catch(std::exception &exc)
    {
    if(m_DeformableLogWidget)
      m_DeformableLogWidget->appendPlainText(
        QString("[SNAP] Failed to load preview: %1").arg(exc.what()));
    return;
    }

  // The most recently added overlay is our preview.
  GenericImageData *gid = m_Driver->GetCurrentImageData();
  if(!gid) return;
  ImageWrapperBase *newest = NULL;
  for(LayerIterator it = gid->GetLayers(OVERLAY_ROLE); !it.IsAtEnd(); ++it)
    {
    ImageWrapperBase *w = it.GetLayer();
    if(w) newest = w;
    }
  if(newest)
    {
    m_DeformablePreviewLayerId = newest->GetUniqueId();
    newest->SetCustomNickname(kPreviewNickname);
    }
}

void RegistrationModel::AdoptPreviewAsMovingImage()
{
  if(m_DeformablePreviewLayerId == 0 || m_DeformableLastPreviewPath.isEmpty())
    return;
  if(!m_Driver) return;

  ImageWrapperBase *w = m_Driver->GetCurrentImageData()->FindLayer(
    m_DeformablePreviewLayerId, false, ALL_ROLES);
  if(!w) return;

  // Mark the preview as the definitive result. A full "replace-moving"
  // swap requires more plumbing (layer role change + affine transform
  // reset) than this dialog should introduce; leaving the wrapper as a
  // permanent overlay preserves the standard SNAP save/context-menu flow.
  w->SetCustomNickname(std::string(kAdoptedNickname));

  m_DeformablePreviewLayerId = 0;
}
