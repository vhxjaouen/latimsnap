#ifndef I2IRUNDIALOG_H
#define I2IRUNDIALOG_H

#include <QWidget>
#include <QString>
#include <string>

class GlobalUIModel;
class ImageToImageModel;
class DeepLearningSegmentationModel;
class QTimer;

namespace Ui
{
class I2IRunDialog;
}

/**
 * Right-dock page for running an image-to-image (I2I) task against a
 * LaTIM-SNAP deep-learning server, e.g. MR -> CT synthesis. The returned
 * image is added as a new overlay on the selected source layer.
 *
 * Server administration is owned exclusively by the Deep Learning page of
 * the Preferences dialog (DeepLearningServerPanel): server registry, task
 * selection, SSH tunnel and local-server lifecycle. This page is read-only
 * about servers - it reports the active server and defers all management
 * to Preferences.
 */
class I2IRunDialog : public QWidget
{
  Q_OBJECT

public:
  I2IRunDialog(ImageToImageModel *i2iModel, GlobalUIModel *parentModel, QWidget *parent = nullptr);
  ~I2IRunDialog();

  /** Re-populate layers, models and the read-only server status. Called
   *  when the page is shown. */
  void Refresh();

private slots:
  void on_btnRun_clicked();
  void on_btnRefreshModels_clicked();
  void on_btnServerManage_clicked();
  void RefreshServerStatus();
  void onPoll();

private:
  void PopulateLayers();
  void PopulateModels();

  /** True if the currently active server is an Image-to-Image server. */
  bool IsActiveServerI2I() const;

  /** Is the currently active server a remote (network / SSH) host? */
  bool IsRemoteServer() const;
  void RefreshAxisState();
  std::string GetSelectedAxis() const;
  std::string GetSelectedFusion() const;
  void SetBusy(bool busy);

  /** The deep-learning (I2I/segmentation) server model, or null. */
  DeepLearningSegmentationModel *GetDLSModel() const;

  /** Default Python venv directory used for the local I2I server. */
  QString GetDefaultVEnvPath() const;

  /** Path of the Python interpreter inside the local I2I venv. */
  QString GetVEnvPython() const;

  void ShowError(const QString &message);

  Ui::I2IRunDialog *ui;
  ImageToImageModel *m_Model;
  GlobalUIModel *m_ParentModel;
  QTimer *m_PollTimer;
  QTimer *m_ServerStatusTimer;

  QString m_ActiveModelId;

  /** Whether the local server was running at the last status refresh, so
   *  model fetching is re-triggered when it starts. */
  bool m_WasLocalServerRunning = false;
};

#endif // I2IRUNDIALOG_H
