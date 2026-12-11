#ifndef I2IRUNDIALOG_H
#define I2IRUNDIALOG_H

#include <QComboBox>
#include <QDialog>
#include <QStringList>
#include <vector>
#include <string>

class GlobalUIModel;
class ImageToImageModel;
class DeepLearningSegmentationModel;
class DeepLearningServerPropertiesModel;
class QTimer;

namespace Ui
{
class I2IRunDialog;
}

/**
 * Dialog for running an image-to-image (I2I) task against a LaTIM-SNAP
 * deep-learning server, e.g. MR -> CT synthesis. The returned image is added
 * as a new overlay on the selected source layer.
 */
class I2IRunDialog : public QDialog
{
  Q_OBJECT

public:
  I2IRunDialog(ImageToImageModel *i2iModel, GlobalUIModel *parentModel, QWidget *parent = nullptr);
  ~I2IRunDialog();

private slots:
  void on_btnRun_clicked();
  void on_btnRefreshModels_clicked();
  void on_btnServerStart_clicked();
  void on_btnServerStop_clicked();
  void on_btnServerSetup_clicked();
  void on_btnServerManage_clicked();
  void on_btnServerTest_clicked();
  void onServerSelectionChanged(int index);
  void RefreshServerStatus();
  void onPoll();
  void on_buttonBox_rejected();

private:
  void PopulateLayers();
  void PopulateModels();
  void PopulateServers();

  /** Number of configured servers (for the server picker). */
  int GetServerCount() const;

  /** Is the currently selected server a remote (network / SSH) host? */
  bool IsRemoteServer() const;
  void RefreshAxisState();
  std::string GetSelectedAxis() const;
  std::string GetSelectedFusion() const;
  void SetBusy(bool busy);
  void ShowError(const QString &message);

  /** The deep-learning (I2I/segmentation) server model, or null. */
  DeepLearningSegmentationModel *GetDLSModel() const;

  /** Default Python venv directory used for the local I2I server. */
  QString GetDefaultVEnvPath() const;

  /**
   * Make sure the Image-to-Image local server entry exists and is the active
   * server, so that this dialog always talks to an I2I server (never the
   * segmentation one). Returns true if a local entry is available.
   */
  bool EnsureI2IServerSelected();

  /** Path of the Python interpreter inside the local I2I venv. */
  QString GetVEnvPython() const;

  /** Run "pip install" of the bundled I2I server into the venv, with a log. */
  void RunServerSetup();

  Ui::I2IRunDialog *ui;
  ImageToImageModel *m_Model;
  GlobalUIModel *m_ParentModel;
  QTimer *m_PollTimer;
  QTimer *m_ServerStatusTimer;

  QString m_ActiveModelId;

  /** Last result shown for the URL field (kept across the status timer ticks). */
  QString m_UrlStatus;
};

#endif // I2IRUNDIALOG_H
